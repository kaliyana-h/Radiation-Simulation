#!/usr/bin/env python3
"""
make_source.py  --  GCR / SPE primary-source generator for the lunar
                    radiation-simulation tool (TOPAS parameter files).

Two source modes, answering the "justify your particle directions" critique:

  GCR  : isotropic field over the unobstructed *upper hemisphere* of the
         lunar surface.  Discretised into zenith rings x azimuth sources,
         each a parallel ("None" angular distribution) disc firing inward,
         following Dobynde & Guo (2021, JGR Planets, 10.1029/2021JE006930).

         Directional weighting (default "solidangle", since 2026-11-15):
         ring boundaries are equally spaced in sin^2(theta), and each ring
         gets histories in proportion to the SOLID ANGLE of its band,
         dOmega/2pi = cos(t1) - cos(t2) (Dobynde & Guo 2021, Eq. 1-2).
         Each disc is perpendicular to its own beam, so the fluence it
         delivers is N/area: an isotropic sky therefore needs N ~ dOmega.
         (The earlier "equal histories per ring" scheme assumed the Lambert
         cos-weighting of flux through a FLAT HORIZONTAL surface; with
         beam-perpendicular discs it reproduces a cos(theta)-weighted sky
         -- steep rays ~2x over-, grazing rays ~2.5x under-represented.
         Kept as the legacy option "equal"; see LUNARSIM_GCR_RING_WEIGHTS.)

  SPE  : a single look-direction (the Sun) with a finite angular spread
         (a cone), i.e. NOT omnidirectional -- the correct shape for a
         solar particle event.

Energy spectrum (GCR): force-field-modulated local interstellar spectrum.
  LIS (protons), Burger et al. (2000) as parameterised by Usoskin et al. (2005).
  The parameterisation is a function of magnetic RIGIDITY P (GV), NOT kinetic
  energy; for a proton P = sqrt(T(T+2 m_p)) with T the per-nucleon kinetic energy:
      J_LIS = 1.9e4 * P^-2.78 / (1 + 0.4866 * P^-2.51)      [/(m^2 s sr GeV)]
  Force-field modulation at potential phi (MV), per-nucleon kinetic T (MeV):
      Phi  = (Z/A) * phi
      J(T) = J_LIS(T+Phi) * [T(T+2E0)] / [(T+Phi)(T+Phi+2E0)]
  Worst case == solar minimum == low phi (deep 2019/2020 minimum ~ 400 MV).

The source blocks reference the host file's d:Ge/BeamRadius and d:So/BeamSpot
(as the existing habitat files already do), so the generated gcr_source.txt
can be pulled into any habitat file with:  includeFile = gcr_source.txt

Usage:
  ./make_source.py                       # GCR, 5 rings x 8 az, phi=400 MV
  ./make_source.py --rings 6 --azimuth 12 --phi 450 --histories 40
  ./make_source.py --mode spe --spe-event aug1972 --spe-zenith 45 --spe-cone 20
  ./make_source.py --standalone --out gcr_demo.txt   # full runnable test file
"""

import argparse
import functools
import math
import os

E0_PROTON = 938.272  # MeV, proton rest energy per nucleon

# Per-nucleon kinetic-energy ceiling for the GCR spectrum (MeV/nucleon).
#
# TOPAS BeamEnergy is TOTAL kinetic energy = T_per_nuc * A, so an ion of mass A
# reaches A times this energy. That is the tension a single constant cannot
# resolve: dose scales per NUCLEON, but Geant4 cost scales with TOTAL energy. At
# 20 GeV/nuc, H is only 20 GeV total (cheap, and truncated well below where it
# stops mattering) while Fe (A=56) is already 1.12 TeV. A per-nucleon ceiling is
# thus the wrong SHAPE for the cap -- it is pinned here by the heaviest ion. At
# the old 1e5 cap, Si hit 2.8 TeV and Fe 5.6 TeV, whose FTFP_BERT_HP showers are
# intractable (a single primary failed to finish in 18 min and exhausted memory).
#
# This value COSTS DOSE: it is a compute compromise, not a free truncation.
# Measured on the 3 m dome (5 cm Al + 30 cm regolith), protons, 12 batches/arm,
# skin annual dose:
#     5 GeV/nuc -> 87.7 mSv | 20 GeV/nuc -> 107.2 mSv | 100 GeV/nuc -> 113.2 mSv
# So this ceiling under-reports proton dose by ~5.6% (4.4 sigma) against 100
# GeV/nuc, for 1.59x the wall time; shrinking increments put the asymptote ~7-8%
# above this value -- a known bias in the NON-conservative direction.
#
# The cause: dose is TAIL-DOMINATED. The 5-20 GeV/nuc slice is 4.27% of proton
# flux but ~22% of skin dose (~5x an average proton, each). Those primaries are
# minimum-ionizing, but they shower through 30 cm of regolith and the SHOWER is
# the dose -- flux fraction is NOT dose fraction, and reasoning from one to the
# other is off by ~5x here. So do NOT lower this to buy runtime (5 GeV/nuc costs
# 18% of dose to save 7% of wall), and do not add a wall-clock guard instead: it
# preferentially kills the slowest = highest-energy = most dose-dominant events,
# which is this same truncation with an undocumented cut point. Raise it PER
# SPECIES when compute allows -- H stays cheap at high ceilings, Fe does not.
#
# Used by BOTH the source generator and dosimetry._gcr_integral so the simulated
# and flux-normalisation spectra cannot drift.
#
# LUNARSIM_GCR_EMAX_PER_NUC overrides it for sensitivity studies (does lowering
# the ceiling to buy runtime change the dose?). Read from the environment rather
# than passed as a flag on purpose: make_source runs as a SUBPROCESS of the
# lunarsim bridge while dosimetry imports this module in the PARENT, and a
# subprocess inherits the parent's environment -- so one variable moves the
# sampled spectrum and the flux normalisation together and they cannot drift.
# A CLI flag would only reach the source and would silently desynchronise them.
GCR_EMAX_PER_NUC = float(os.environ.get("LUNARSIM_GCR_EMAX_PER_NUC", 2.0e4))  # 20 GeV/nucleon

# GCR spectral-SHAPE model for heavy ions. Two choices:
#
#   "pernuc"   (default, the validated baseline): every species borrows the
#              proton LIS shape, evaluated at its own per-nucleon modulated
#              energy Tm. This is the "universal in energy-per-nucleon" ansatz.
#
#   "rigidity" (per-element test): evaluate the proton LIS at the proton energy
#              that shares the ion's RIGIDITY, R = (A/Z)*sqrt(Tm(Tm+2E0)).
#              Rigidity -- not energy-per-nucleon -- is the variable in which the
#              GCR LIS is approximately universal and is the correct heliospheric
#              propagation variable (the basis of the ISO 15390 / Matthiae 2013
#              force-field models). Because A/Z ~ 2 for heavy ions, this shifts
#              their effective sampling energy up, and more at low energy than
#              high, HARDENING the normalised heavy-ion spectrum relative to the
#              proton-shape ansatz. Proton-preserving BY CONSTRUCTION: for Z=A=1,
#              R = sqrt(Tm(Tm+2E0)) and the rigidity-matched proton energy is
#              exactly Tm, so the proton baseline is byte-identical.
#
# CRITICAL -- this is a SOURCE-ONLY knob, unlike LUNARSIM_GCR_EMAX_PER_NUC which
# BOTH make_source and dosimetry read. It is read ONLY here, so dosimetry's flux
# normalisation stays on the "pernuc" integral and each species' TOTAL number
# flux is held frozen at its anchored (Chang'E-4-validated absorbed-dose) value.
# That is deliberate: the test redistributes a FIXED number of particles in
# energy according to the per-element shape and asks whether that alone moves the
# effective dose -- the iter-4 discipline (change the shape, hold the flux). It
# is a controlled probe, not the shipped model, so the source/normalisation
# "cannot drift" rule is intentionally relaxed here (flux is pinned by hand).
GCR_SHAPE = os.environ.get("LUNARSIM_GCR_SHAPE", "pernuc")

# LIS variable knob (reproducibility, NOT a physics choice). The Burger/Usoskin
# parameterisation is a function of magnetic RIGIDITY P (GV); "rigidity" (default,
# correct) converts kinetic energy T -> P before evaluating it. "energy" reproduces
# the legacy pre-fix behaviour that evaluated the form AT kinetic energy directly --
# kept ONLY so the LIS-fix before/after (paper/rerun harness) can regenerate the old
# spectrum for an apples-to-apples MC comparison. Leave it at "rigidity" for all real
# runs. Read here AND by dosimetry (via _load_make_source), so the sampled spectrum
# and the flux normalisation stay on the same form and cannot drift.
GCR_LIS_VAR = os.environ.get("LUNARSIM_GCR_LIS", "rigidity")

# Per-element GCR LIS model selector -- the thin-wall <Q> over-read fix.
#
#   "none"        (legacy baseline, default until 2026-10-28): every species borrows the proton
#                 LIS shape scaled per nucleon with species modulation
#                 Phi=(Z/A)*phi (the "proton-clone" ansatz). Byte-for-byte the
#                 validated behaviour. lis_proton + gcr_spectrum(shape=...) as before.
#
#   "matthia2013" (per-element fix): replace the proton-clone spectrum with the
#                 Matthiae et al. 2013 DLR "modified ISO" per-element GCR model
#                 (Adv. Space Res. 51(3) 329-338, doi:10.1016/j.asr.2012.09.022;
#                 coefficients verbatim from ssc-maire/CosRayModifiedISO). Each
#                 element Z=1-28 gets its OWN analytic spectrum; a single solar
#                 parameter W carries the modulation (force-field-NATIVE, unlike
#                 BON2020 which needs a Fokker-Planck solve -- see memory
#                 let-scorer-thin-qbar-rootcause). W is mapped from the tool's phi
#                 by matching the Matthiae proton SHAPE to the tool's own
#                 Burger/Usoskin+force-field proton spectrum (flux<->flux, NOT a
#                 dose target) so the switch is self-consistent at any phi.
#
# WHY this fixes the over-read (validated target-blind on the laptop,
# paper/mattia2013_lis_fold.py): the proton-clone ansatz over-weights every
# non-proton (modulation Phi=(Z/A)*phi under-modulates Z<A ions) AND carries
# heavy abundances ~3x too high, driving <Q>(0)=11.3 vs the arbiter 5.6. The
# Matthiae per-element LIS lands <Q>(0)=6.2, He/H=0.44 (measured 0.43), and the
# H/He dose split inside the Hong-2019 bands -- because the per-element spectra
# and relative abundances are physical, not proton-cloned.
#
# Read by BOTH make_source (beam shape + gcr_spectrum) AND dosimetry
# (_raw_gcr_integral flux normalisation) via dosimetry.set_perelement_model, so
# the sampled spectrum and the flux normalisation cannot drift (same discipline
# as GCR_LIS_VAR). The proton ABSOLUTE calibration is untouched: dosimetry pins
# H to the reference flux, and the per-element structure comes from the model's
# own coefficients.
# Default "perelement" (since 2026-10-28; was "none") -- must match
# dosimetry.PERELEMENT_MODEL's default, or a subprocess launched without the env
# would sample a different spectrum than the parent normalises.
GCR_PERELEMENT = os.environ.get("LUNARSIM_GCR_PERELEMENT", "perelement")

# How the GCR histories are shared between zenith rings.
# "solidangle" (DEFAULT since 2026-11-15): ring share ∝ the solid angle ΔΩ of its
#   sin²-band. Each disc is perpendicular to its own beam, so the fluence it
#   delivers is N/area -- an ISOTROPIC sky therefore needs N ∝ ΔΩ (Dobynde & Guo
#   2021 Eq. 1-2).
# "equal" (legacy, default until 2026-11-15): every source gets the same
#   histories, which reproduces a cosθ-weighted sky (steep rays over-, grazing
#   rays under-weighted). Kept for reproducing pre-2026-11-15 results.
# PC A/B (paper/ring_weighting_ab.py, n=2 each): buried150 solidangle/equal skin
#   E 0.844±0.013, phantom 0.84±0.08; al54 dome control skin 0.98±0.015, phantom
#   0.95±0.12 (no effect where the wall is the same in every direction).
# Total primaries are unchanged either way (outer-gauge normalisation intact).
# Must match dosimetry.RING_WEIGHTS_DEFAULT (provenance stamp).
RING_WEIGHT_SCHEMES = ("equal", "solidangle")
GCR_RING_WEIGHTS = os.environ.get("LUNARSIM_GCR_RING_WEIGHTS", "solidangle")

# Horizon mask (2026-12-02, opt-in; 0 = flat open plain, the validated default and
# byte-identical source). Terrain (crater rim, ridge) blocks every sky direction
# below elevation alpha, i.e. zenith > 90 - alpha. The rings are re-spaced equally
# in sin^2(theta) over the OPEN cap [0, cos^2 alpha] with the same total histories
# (solid-angle shares renormalised), so the run is a per-primary estimate on the
# open sky. The outer gauge counts every launched primary, so the flood
# normalisation must multiply by the open fraction f_open = Omega_open / 2 pi =
# 1 - sin(alpha) (dosimetry.sky_open_fraction) -- otherwise the gauge would cancel
# the mask. Primaries that would come through the rim are taken as fully stopped
# (km of rock); the rim's own albedo is NOT modelled (slight under-read).
def open_sky_fraction(horizon_deg=0.0):
    """Omega_open / 2 pi for a uniform horizon elevation (isotropic sky)."""
    a = float(horizon_deg)
    if not 0.0 <= a < 90.0:
        raise ValueError(f"horizon elevation must be in [0, 90) deg, got {a!r}")
    return 1.0 - math.sin(math.radians(a))


# Full-sphere sky (2026-12-15, orbit scenario, opt-in; "upper" = the surface
# hemisphere, the validated default and byte-identical source). In free space /
# lunar orbit the GCR arrives from 4 pi minus the Moon's disc. The upper rings are
# unchanged; the lower hemisphere is mirrored as rings in NADIR angle nu, equally
# spaced in sin^2(nu) over the unblocked part [beta, 90 deg], beta = the Moon
# cone half-angle about nadir (Omega_moon = 4 pi f = 2 pi (1 - cos beta)). The
# SAME total histories are split by solid angle over the 4 pi - Omega_moon sky.
# A uniform parallel beam's chord set is inversion-symmetric, so a full-sphere
# outer gauge reads the same fluence per primary as the hemisphere gauge did
# with 2 pi primaries: the flood normalisation keeps CAL and the gauge term and
# multiplies the sky flux by full_sky_factor(f) = 2 (1 - f) (dosimetry). The
# Moon's own albedo is NOT modelled (negligible in NRHO, f ~ 0.0015).
SKY_MODES = ("upper", "full")


def moon_block_halfangle_deg(moon_block=0.0):
    """Half-angle (deg, about nadir) of the cone holding a fraction f of 4 pi."""
    f = float(moon_block)
    if not 0.0 <= f < 0.5:
        raise ValueError(f"moon_block (fraction of 4pi) must be in [0, 0.5), got {f!r}")
    return math.degrees(math.acos(1.0 - 2.0 * f))


def full_sky_factor(moon_block=0.0):
    """Open sky in units of the 2 pi hemisphere: 2 (1 - f)."""
    moon_block_halfangle_deg(moon_block)                 # validates the range
    return 2.0 * (1.0 - float(moon_block))


def moon_block_fraction(altitude_km, moon_radius_km=1737.4):
    """Fraction of 4 pi subtended by the Moon from a given altitude (point orbit)."""
    r = moon_radius_km + float(altitude_km)
    if r <= moon_radius_km:
        raise ValueError("altitude must be > 0 km")
    return 0.5 * (1.0 - math.sqrt(1.0 - (moon_radius_km / r) ** 2))


# --------------------------------------------------------------------------
# Matthiae et al. 2013 (DLR modified-ISO) per-element GCR LIS
# --------------------------------------------------------------------------
# Coefficients (Z-ordered, index Z-1) VERBATIM from the reference implementation
# ssc-maire/CosRayModifiedISO internalFunctions/pythonModifiedISO.py (the paper's
# Eq. set). Abundance is baked into C_I, so the per-element flux integrals ARE the
# physical relative abundances.
_MAT_AI = (1.0, 4.0, 6.9, 9.0, 10.8, 12.0, 14.0, 16.0, 19.0, 20.2,
           23.0, 24.3, 27.0, 28.1, 31.0, 32.1, 35.4, 39.9, 39.1, 40.1,
           44.9, 47.9, 50.9, 52.0, 54.9, 55.8, 58.9, 58.7)
_MAT_CI = (1.85e4, 3.69e3, 19.5, 17.7, 49.2, 103.0, 36.7, 87.4, 3.19, 16.4,
           4.43, 19.3, 4.17, 13.4, 1.15, 3.06, 1.30, 2.33, 1.87, 2.17,
           0.74, 2.63, 1.23, 2.12, 1.14, 9.32, 0.10, 0.48)
_MAT_GAMMAI = (2.74, 2.77, 2.82, 3.05, 2.96, 2.76, 2.89, 2.70, 2.82, 2.76,
               2.84, 2.70, 2.77, 2.66, 2.89, 2.71, 3.00, 2.93, 3.05, 2.77,
               2.97, 2.99, 2.94, 2.89, 2.74, 2.63, 2.63, 2.63)
_MAT_ALPHAI = (2.85, 3.12, 3.41, 4.30, 3.93, 3.18, 3.77, 3.11, 4.05, 3.11,
               3.14, 3.65, 3.46, 3.00, 4.04, 3.30, 4.40, 4.33, 4.49, 2.93,
               3.78, 3.79, 3.50, 3.28, 3.29, 3.01, 4.25, 3.52)
_MAT_EMIN = 10.0   # MeV/n -- model validity floor (ref impl raises below ~11)

# Representative-ion -> member-Z map. The MC transports 5 representative ions
# (H/He/C/Si/Fe); under Matthiae each representative carries the abundance-weighted
# SUM of its member elements' per-element spectra and the group-summed abundance,
# so the full 28-element model informs the beam shape and flux while the existing
# 5-species transport/kernel infrastructure (node grids, anchors, R values) is
# reused unchanged. A z not in this map is treated as the single element (z,).
MATTHIA_GROUP_ZS = {
    1:  (1,),
    2:  (2,),
    6:  tuple(range(3, 10)),    # Z=3-9  (CNO + light), rep C
    14: tuple(range(10, 21)),   # Z=10-20 (Ne-Ca),      rep Si
    26: tuple(range(21, 29)),   # Z=21-28 (Fe peak),    rep Fe
}


def mattia_flux(z, e_mevn, W):
    """Matthiae-2013 differential flux [particles cm^-2 s^-1 sr^-1 (MeV/n)^-1] for
    element z (1-28) at per-nucleon kinetic energy e_mevn (MeV/n) and solar
    modulation W (0-200; low W ~ solar min ~ high GCR). Verbatim model."""
    i = z - 1
    A = _MAT_AI[i]
    m = 0.938 if z == 1 else 0.939          # GeV/n per-nucleon rest mass
    c = _MAT_CI[i]
    alpha = _MAT_ALPHAI[i]
    gamm = _MAT_GAMMAI[i]
    x = 1e-3 * e_mevn                        # MeV/n -> GeV/n
    s = math.sqrt(x * (x + 2.0 * m))
    rigidity = (A / z) * s                   # GV
    beta = s / (x + m)
    R0 = 0.37 + 0.0003 * (W ** 1.45)
    delta = 0.02 * W + 4.7
    phi = c * (beta ** alpha) / (rigidity ** gamm) * (rigidity / (rigidity + R0)) ** delta
    return 1e-4 * phi * (A / z) * 1e-3 / beta


def _mattia_group_zs(rep_z):
    return MATTHIA_GROUP_ZS.get(rep_z, (rep_z,))


def mattia_group_flux(rep_z, e_mevn, W):
    """Sum of member-element Matthiae fluxes for a representative ion (per-nucleon
    energy e_mevn). For H/He this is the single element; for C/Si/Fe it is the
    abundance-weighted member sum (abundance is in each element's C_I)."""
    return sum(mattia_flux(z, e_mevn, W) for z in _mattia_group_zs(rep_z))


@functools.lru_cache(maxsize=256)
def _mattia_group_integral(rep_z, W, emin, emax, n):
    """Trapezoidal integral of the group Matthiae flux over per-nucleon energy
    [emin, emax] MeV/n (shape integral; relative units)."""
    lo = max(emin, _MAT_EMIN)
    if emax <= lo:
        return 0.0
    tot = 0.0
    tp = fp = None
    for k in range(n):
        e = lo * (emax / lo) ** (k / (n - 1))
        f = mattia_group_flux(rep_z, e, W)
        if tp is not None:
            tot += 0.5 * (f + fp) * (e - tp)
        tp, fp = e, f
    return tot


W_REF_PHI_MV = 400.0      # anchor phase (solar min) for the phi -> W swing match
W_SWING_CUT_MEV = 1000.0  # proton energy floor of the swing-match integral


def _forcefield_proton_rig(e_mev, phi_MV):
    """Tool's Burger/Usoskin LIS (RIGIDITY form, fixed regardless of GCR_LIS_VAR)
    force-field modulated to phi -- the reference spectrum the W map matches."""
    mp_GeV = E0_PROTON / 1000.0
    Tm = e_mev + phi_MV
    T_GeV = Tm / 1000.0
    P_GV = math.sqrt(T_GeV * (T_GeV + 2.0 * mp_GeV))
    lis = 1.9e4 * P_GV ** (-2.78) / (1.0 + 0.4866 * P_GV ** (-2.51))
    return lis * (e_mev * (e_mev + 2.0 * E0_PROTON)) / (Tm * (Tm + 2.0 * E0_PROTON))


def _proton_integral_above(f, cut_mev, emax_mev=1e5, n=300):
    es = [cut_mev * (emax_mev / cut_mev) ** (k / n) for k in range(n + 1)]
    return sum(0.5 * (f(a) + f(b)) * (b - a) for a, b in zip(es, es[1:]))


@functools.lru_cache(maxsize=4)
def _matthia_W_ref():
    """W of the anchor phase (phi = W_REF_PHI_MV) from a mean-subtracted log-SHAPE
    fit of the Matthiae proton spectrum to the force-field one over 100 MeV-10 GeV.
    Gives W=4 at phi=400, consistent with Matthiae's W~0 at the Dec-2009 minimum.
    The shape fit is used ONLY for this anchor: it ignores the flux drop between
    phases, so used at every phi (the pre-2026-11-17 map) it under-modulated solar
    max (phi 1100 -> W 90 instead of ~122)."""
    es = [100.0 * (10000.0 / 100.0) ** (k / 20) for k in range(21)]
    ltp = [math.log(_forcefield_proton_rig(e, W_REF_PHI_MV)) for e in es]
    mtp = sum(ltp) / len(ltp)
    best_err, best_W = float("inf"), 0
    for Wi in range(201):
        lm = [math.log(mattia_flux(1, e, float(Wi))) for e in es]
        mm = sum(lm) / len(lm)
        err = sum(((lm[i] - mm) - (ltp[i] - mtp)) ** 2 for i in range(len(es)))
        if err < best_err:
            best_err, best_W = err, Wi
    return float(best_W)


@functools.lru_cache(maxsize=4)
def _matthia_swing_table():
    """Matthiae proton integral above W_SWING_CUT_MEV, relative to W_ref, for
    integer W in [0, 200] (monotone decreasing in W)."""
    W_ref = _matthia_W_ref()
    ref = _proton_integral_above(lambda e: mattia_flux(1, e, W_ref), W_SWING_CUT_MEV)
    return tuple(
        _proton_integral_above(lambda e, W=float(Wi): mattia_flux(1, e, W),
                               W_SWING_CUT_MEV) / ref
        for Wi in range(201))


@functools.lru_cache(maxsize=64)
def matthia_W_for_phi(phi_MV):
    """Map the tool's force-field modulation phi (MV) to the Matthiae solar
    parameter W by matching the SOLAR-CYCLE SWING of the proton flux above
    1 GeV (the energies that drive dose behind thick walls): W is chosen so that
    J_Matthiae(>1 GeV; W) / J_Matthiae(>1 GeV; W_ref) equals
    J_ff(>1 GeV; phi) / J_ff(>1 GeV; 400 MV), with W_ref = 4 at phi = 400 from a
    spectral-shape fit (see _matthia_W_ref). Flux<->flux, NOT a dose target.
    The match is insensitive to the cut (0.1/0.5/1/3 GeV give W 118-125 at
    phi 1100). Result: phi 400/650/1100 -> W 4/63/122, consistent with Matthiae's
    own convention (W=0 Dec-2009 minimum, W=150 the 1990 extreme maximum).
    History: until 2026-11-17 the shape fit was used at every phi (W 4/49/90),
    which discards the flux drop between phases and under-modulated solar max
    (thick-wall swing 1.59x vs ~1.9-2.3 free-space literature, TP-3682/Liu 2025);
    until 2026-11-16 it also honoured GCR_LIS_VAR (W 0/3/61 for the flood).
    Always uses the RIGIDITY-form LIS so flood and kernel share one W.
    Returns an integer-valued W in [0, 200]."""
    target = (_proton_integral_above(lambda e: _forcefield_proton_rig(e, phi_MV),
                                     W_SWING_CUT_MEV)
              / _proton_integral_above(lambda e: _forcefield_proton_rig(e, W_REF_PHI_MV),
                                       W_SWING_CUT_MEV))
    table = _matthia_swing_table()
    best_W = min(range(len(table)), key=lambda Wi: abs(math.log(table[Wi] / target)))
    return float(best_W)


def mattia_norm_integral(rep_z, phi_MV, emin_mev, emax_mev, n=400):
    """Matthiae group flux integral over [emin, emax] MeV/n, NORMALISED so that the
    FULL-range (10 MeV/n .. GCR_EMAX_PER_NUC) integral equals the PROTON full-range
    integral for every species. This preserves make_source/dosimetry's contract
    `real_flux = abundance * calib * raw_integral`: with abundance = the Matthiae
    group abundance rel. H, the per-species total lands at abundance*proton_flux and
    the per-energy-bin fractions follow the element's own Matthiae shape. The proton
    absolute calibration is therefore untouched; only the shape and relative
    abundances change. See GCR_PERELEMENT."""
    W = matthia_W_for_phi(phi_MV)
    full_z = _mattia_group_integral(rep_z, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    if full_z <= 0.0:
        return 0.0
    full_p = _mattia_group_integral(1, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    frac = _mattia_group_integral(rep_z, W, emin_mev, emax_mev, n) / full_z
    return frac * full_p


def mattia_group_abundance(rep_z, phi_MV):
    """Matthiae group abundance relative to H (ratio of full-range group flux
    integrals). This is the physical relative abundance that replaces the
    proton-clone GCR_COMPOSITION abundances when GCR_PERELEMENT='matthia2013'."""
    W = matthia_W_for_phi(phi_MV)
    full_z = _mattia_group_integral(rep_z, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    full_p = _mattia_group_integral(1, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    return full_z / full_p if full_p > 0 else 0.0


# --------------------------------------------------------------------------
# SINGLE-ELEMENT variants (per-element composition, GCR_PERELEMENT='perelement').
# Identical to the group functions but they NEVER group: z=6/14/26 are treated as
# the single element, not as the Z3-9 / Z10-20 / Z21-28 band representative. Each
# element's own abundance is already baked into its Matthiae C_I, so mattia_flux(z)
# is the true per-element differential flux. For z=1/2 these return exactly the
# group values (the H/He groups are themselves single elements).
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=512)
def _mattia_element_integral(z, W, emin, emax, n):
    """Trapezoidal integral of ONE element's Matthiae flux over per-nucleon energy
    [emin, emax] MeV/n (shape integral; relative units). Single-element twin of
    _mattia_group_integral -- never sums a band."""
    lo = max(emin, _MAT_EMIN)
    if emax <= lo:
        return 0.0
    tot = 0.0
    tp = fp = None
    for k in range(n):
        e = lo * (emax / lo) ** (k / (n - 1))
        f = mattia_flux(z, e, W)
        if tp is not None:
            tot += 0.5 * (f + fp) * (e - tp)
        tp, fp = e, f
    return tot


def mattia_element_norm_integral(z, phi_MV, emin_mev, emax_mev, n=400):
    """Single-element twin of mattia_norm_integral: element z's flux integral over
    [emin, emax] MeV/n, normalised so its FULL-range integral equals the PROTON
    full-range integral. Preserves the `real_flux = abundance*calib*raw_integral`
    contract per element (proton absolute calibration untouched); z=6/14/26 are NOT
    band reps here. Used when GCR_PERELEMENT='perelement'."""
    W = matthia_W_for_phi(phi_MV)
    full_z = _mattia_element_integral(z, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    if full_z <= 0.0:
        return 0.0
    full_p = _mattia_element_integral(1, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    frac = _mattia_element_integral(z, W, emin_mev, emax_mev, n) / full_z
    return frac * full_p


def mattia_element_abundance(z, phi_MV):
    """Single-element Matthiae abundance rel. H (ratio of full-range single-element
    flux integrals). Unlike mattia_group_abundance, z=6/14/26 return only their own
    element's abundance, not the band sum -- for the per-element composition."""
    W = matthia_W_for_phi(phi_MV)
    full_z = _mattia_element_integral(z, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    full_p = _mattia_element_integral(1, W, _MAT_EMIN, GCR_EMAX_PER_NUC, 4000)
    return full_z / full_p if full_p > 0 else 0.0


# --------------------------------------------------------------------------
# Energy spectra
# --------------------------------------------------------------------------
def lis_proton(T_GeV):
    """Local interstellar proton spectrum J_LIS at per-nucleon kinetic energy
    T (GeV), from the Burger et al. (2000) parameterisation given by Usoskin
    et al. (2005). That form is a function of magnetic RIGIDITY P (GV): for a
    proton P = sqrt(T(T + 2 m_p)), m_p = 0.938272 GeV. Evaluating it at kinetic
    energy directly (as earlier revisions did) over-weights the sub-GeV flux
    because P > T there; converting T -> P here makes the code match the cited
    source. Returns the differential intensity in /(m^2 s sr GeV). Both the
    source generator and dosimetry._raw_gcr_integral call this one function, so
    the sampled spectrum and the flux normalisation move together and cannot
    drift. The LUNARSIM_GCR_LIS knob selects "rigidity" (default, correct) or
    "energy" (legacy reproduction only). See paper/CODE_REFERENCES.md
    (LIS-variable verification)."""
    mp_GeV = E0_PROTON / 1000.0
    if GCR_LIS_VAR == "energy":                # legacy pre-fix form: evaluate AT T
        P_GV = T_GeV
    else:                                      # "rigidity" (default, correct): T -> P
        P_GV = math.sqrt(T_GeV * (T_GeV + 2.0 * mp_GeV))      # rigidity, GV
    return 1.9e4 * P_GV ** (-2.78) / (1.0 + 0.4866 * P_GV ** (-2.51))


def _rigidity_equiv_proton_MeV(Tm, z, a):
    """Proton kinetic energy (MeV) sharing the ion's rigidity at per-nucleon
    modulated energy Tm. R = (A/Z)*sqrt(Tm(Tm+2E0)); T_p = sqrt(R^2+E0^2)-E0.
    For a proton (z=a=1) this returns Tm exactly, preserving the baseline."""
    R = (a / z) * math.sqrt(Tm * (Tm + 2 * E0_PROTON))
    return math.sqrt(R * R + E0_PROTON * E0_PROTON) - E0_PROTON


# Points on the log energy grid handed to TOPAS. TOPAS "Continuous" interpolates the
# density LINEARLY between points, which on a steeply falling, log-spaced spectrum
# over-weights the upper part of every segment. At 28 points (the value until
# 2026-11-16) that over-sampled the >1 GeV/n flux by ~1.3% and the >10 GeV/n flux by
# ~4% (mean energy +2%) relative to the analytic spectrum dosimetry normalises
# against; at 100 points both are within 0.3%. Measured by
# integrating TOPAS's piecewise-linear density against a 2000-point reference.
SPECTRUM_POINTS = 100


def gcr_spectrum(phi_MV, z=1, a=1, emin=10.0, emax=GCR_EMAX_PER_NUC, n=SPECTRUM_POINTS,
                 shape=None):
    """Force-field-modulated per-nucleon spectrum on a log energy grid.

    `shape` selects the heavy-ion spectral-shape model ("pernuc" default,
    "rigidity" for the per-element test); defaults to the GCR_SHAPE env knob.
    Returns (energies_MeV, weights) where weights are relative dN/dE
    (TOPAS normalises them internally)."""
    if shape is None:
        shape = GCR_SHAPE
    # Per-element Matthiae model (GCR_PERELEMENT='matthia2013') OVERRIDES the
    # proton-clone shape knob: each representative ion carries its group's summed
    # Matthiae spectrum, with W mapped from phi. The force-field factor/rigidity
    # path is bypassed -- Matthiae carries its own modulation (R0, delta via W).
    #
    # 'perelement' (the default) uses the SINGLE-ELEMENT Matthiae flux, matching the
    # normalisation dosimetry applies under that model (mattia_element_norm_integral).
    # Until 2026-11-16 'perelement' fell through to the proton-clone force-field
    # branch below, so any caller that did not first map it to 'matthia2013' (the CLI,
    # regolith_sweep, trajviz) sampled a spectrum shape that did not match its
    # normalisation. The flood was unaffected: jobs maps 'perelement' -> 'matthia2013'
    # (dosimetry.flood_model_for) before calling this.
    if GCR_PERELEMENT in ("matthia2013", "perelement"):
        W = matthia_W_for_phi(phi_MV)
        flux = mattia_group_flux if GCR_PERELEMENT == "matthia2013" else mattia_flux
        energies, weights = [], []
        for k in range(n):
            T = emin * (emax / emin) ** (k / (n - 1))     # per-nucleon KE, MeV
            energies.append(T * a)        # TOPAS BeamEnergy = TOTAL kinetic energy
            weights.append(flux(z, T, W))
        wmax = max(weights)
        return energies, [w / wmax for w in weights]
    if GCR_PERELEMENT != "none":
        raise ValueError(f"unknown GCR per-element model {GCR_PERELEMENT!r} "
                         "(expected 'none', 'matthia2013' or 'perelement')")
    Phi = (z / a) * phi_MV  # effective modulation in MeV for this species
    energies, weights = [], []
    for k in range(n):
        T = emin * (emax / emin) ** (k / (n - 1))     # per-nucleon KE, MeV
        Tm = T + Phi
        factor = (T * (T + 2 * E0_PROTON)) / (Tm * (Tm + 2 * E0_PROTON))
        if shape == "rigidity":
            T_lis = _rigidity_equiv_proton_MeV(Tm, z, a)  # == Tm for protons
        else:
            T_lis = Tm
        j = lis_proton(T_lis / 1000.0) * factor
        energies.append(T * a)        # TOPAS BeamEnergy = TOTAL kinetic energy
        weights.append(j)
    wmax = max(weights)
    weights = [w / wmax for w in weights]             # scale to peak 1.0
    return energies, weights


# --------------------------------------------------------------------------
# Energy stratification (variance reduction for the flood MC)
# --------------------------------------------------------------------------
# A stratified flood splits one species' Continuous spectrum into K energy bands
# and transports each band in its own TOPAS run; jobs.py recombines them with
# the band probabilities p_k (combined ratio estimator, exact at K=1).
#
# TOPAS "Continuous" semantics (OpenTOPAS primary/TsVGenerator.cc): the given
# points are PREPENDED with (0 MeV, weight 0) and the density is piecewise-LINEAR
# between points (trapezoid cumulative, inverted per segment). So a band whose
# first point is above the lowest grid energy would gain a spurious 0->E_j ramp.
# Every upper band therefore starts with a zero-weight GUARD point at
# E_j*(1-STRATUM_GUARD_REL): the prepended 0 -> guard segment is then weight 0
# everywhere, and only a sliver [E_j(1-d), E_j] of half-weight ramp is added
# (relative area ~d/2 of one segment, ~1e-7 of the band -- negligible, and it is
# counted in p_k, so the estimator matches what TOPAS actually samples).
# The lowest band keeps the natural 0 -> E_min ramp, exactly as the continuous run.
STRATUM_GUARD_REL = 1e-6
STRATUM_FMT = "{:.12g}"          # wider than _fmt_vec's 6g so the guard survives


def stratum_edges(n, strata):
    """Grid-index band edges [b_0=0, ..., b_K=n-1], ~equal in log E (the grid is
    log-spaced). Bands share their edge points, so no interpolation is needed."""
    if not 1 <= strata <= n - 1:
        raise ValueError(f"strata must be in 1..{n - 1}, got {strata}")
    return [round(k * (n - 1) / strata) for k in range(strata + 1)]


def stratum_spectrum(energies, weights, strata, stratum):
    """(energies, weights) emitted for band `stratum` (0-based) of `strata`.
    strata == 1 returns the input unchanged (byte-identical continuous run)."""
    if strata == 1:
        if stratum != 0:
            raise ValueError("stratum must be 0 when strata == 1")
        return list(energies), list(weights)
    if not 0 <= stratum < strata:
        raise ValueError(f"stratum must be in 0..{strata - 1}, got {stratum}")
    b = stratum_edges(len(energies), strata)
    lo, hi = b[stratum], b[stratum + 1]
    e = list(energies[lo:hi + 1])
    w = list(weights[lo:hi + 1])
    if lo > 0:
        e.insert(0, e[0] * (1.0 - STRATUM_GUARD_REL))
        w.insert(0, 0.0)
    # round-trip through the emitted format so areas match TOPAS's input exactly
    return ([float(STRATUM_FMT.format(v)) for v in e],
            [float(STRATUM_FMT.format(v)) for v in w])


def topas_area(energies, weights):
    """Total weight TOPAS integrates for a Continuous spectrum: trapezoid over the
    points with (0, 0) prepended (TsVGenerator fSpectrumWeightSums)."""
    area, pe, pw = 0.0, 0.0, 0.0
    for e, w in zip(energies, weights):
        area += 0.5 * (w + pw) * (e - pe)
        pe, pw = e, w
    return area


def stratum_fractions(energies, weights, strata):
    """p_k = TOPAS area of band k / sum of band areas (sums to 1 exactly). The
    sum differs from the unsplit area only by the guard slivers (~1e-7)."""
    areas = [topas_area(*stratum_spectrum(energies, weights, strata, k))
             for k in range(strata)]
    tot = sum(areas)
    return [a / tot for a in areas]


def _proton_rigidity_MV(E_MeV):
    """Proton magnetic rigidity R = pc/|q| (MV) at kinetic energy E (MeV).
    R = sqrt(E (E + 2 mp)); for protons |q|=1 so R[MV] == pc[MeV]."""
    return math.sqrt(E_MeV * (E_MeV + 2.0 * E0_PROTON))


# Worst-case ("solar maximum") design SPE proton events.  A solar particle
# event peaks at SOLAR MAXIMUM (active Sun -> flares/CMEs) -- the opposite phase
# to the GCR background (worst at solar minimum).
#
# SHIPPED SPECTRA (since 2026-11-29): Koldobskiy, Raukunen, Vainio, Kovaltsov &
# Usoskin (2021), A&A 647, A132 (arXiv:2101.10234), "K2021".  They reconstruct the
# event-integrated OMNIDIRECTIONAL free-space proton fluence of each GLE from
# neutron monitors + spacecraft, as a modified Band function of rigidity R [GV]
# (their Eqs 1-3, Table 2):
#     F(>R) = J1 R^-g1 exp(-R/R1)                  R <  Rb
#     F(>R) = J2 R^-g2 exp(-R/R2)                  R >= Rb
#     g0 = g2 - g1,  R0 = R1 R2/(R2 - R1),  Rb = g0 R0,  J1 = J2 Rb^-g0 exp(g0)
# R2 = "+inf" (Table 2: >100 GV) = no exponential above the break.  A design event
# is a whole episode, so its GLEs are summed (SPE_EVENT_GLES).  The fit is valid
# for R > 168 MV (T > 15 MeV); below that the Band form is extrapolated.
#
# Why K2021 replaced King.  The earlier single exponential in rigidity (King 1974,
# dN/dR ~ exp(-R/R0)) has no hard tail: for Feb-1956 it had 5.6x too little fluence
# above 1 GeV, so the deep (BFO) dose behind 147.5 g/cm2 was understated 1.75x
# (paper/spe_k2021_compare.py).  It also overstated the soft Aug-1972 dose behind
# walls by 1.25-1.6x.  The King form is kept as a LEGACY option (spectrum="king",
# or any explicit r0_MV / e0_MeV) for reproducing earlier runs.
#
# Which event is "worst" depends on shielding, and this is a genuine physics
# fork worth stating: behind THIN shielding / for SKIN + acute risk the soft,
# huge-fluence Aug 1972 dominates; behind THICK regolith (the tool's validated
# 147 g/cm2 case) the soft protons are stopped and a HARD event (Feb 1956)
# drives the residual deep-organ/BFO dose.  The ordering is the same under
# K2021 and King.
#
# SPE_EVENTS: (R0_MV, phi_gt30_cm2, note).  R0 and phi_gt30 are the LEGACY King
# parameters (design-reference approximations of each event; the King shape is
# normalised to phi_gt30 above 30 MeV).  The shipped K2021 fluence above 30 MeV is
# spe_integral_fluence(event).
SPE_EVENTS = {
    "aug1972": (100.0, 5.0e9,
                "Aug 1972 (GLE 24+25) -- soft, extreme fluence; worst for skin / thin shielding"),
    "oct1989": (150.0, 1.5e9,
                "Oct 1989 (GLE 43+44+45) -- harder spectrum, large fluence"),
    "feb1956": (220.0, 1.0e9,
                "Feb 1956 (GLE 5) -- hardest modern event; worst behind thick shielding"),
}

SPE_SPECTRUM_MODELS = ("k2021", "king")
SPE_SPECTRUM_DEFAULT = "k2021"

# K2021 Table 2: GLE -> (gamma1, R1 [GV], J2 [/cm2], gamma2, R2 [GV], Rb [GV], Delta %).
# Rb is the paper's printed break (recomputed from the others; unit-tested to 1%);
# Delta is the fit's quoted accuracy.
K2021_GLE = {
    5:  (1.59, 0.770, 1.63e8, 4.84, 8.614, 2.748, 21.0),
    24: (2.02, 0.152, 4.35e6, 11.96, math.inf, 1.511, 26.7),
    25: (1.53, 0.039, 2.60e5, 5.07, math.inf, 0.138, 21.5),
    43: (-1.21, 0.109, 6.59e6, 4.44, 2.960, 0.639, 13.5),
    44: (0.35, 0.122, 1.84e6, 6.07, 5.807, 0.713, 15.6),
    45: (-1.77, 0.077, 1.19e7, 2.95, 1.131, 0.390, 13.0),
}
SPE_EVENT_GLES = {"feb1956": (5,), "aug1972": (24, 25), "oct1989": (43, 44, 45)}
K2021_FIT_MIN_MEV = 15.0          # R > 168 MV


def k2021_band_params(g1, r1, j2, g2, r2):
    """(g0, R0, Rb, J1) of the K2021 modified Band function (their Eqs 2-3)."""
    g0 = g2 - g1
    r0 = r1 if r2 == math.inf else r1 * r2 / (r2 - r1)
    rb = g0 * r0
    j1 = j2 * rb ** (-g0) * math.exp(g0)
    return g0, r0, rb, j1


def k2021_gle_integral(r_gv, gle):
    """K2021 integral omnidirectional fluence F(>R) [/cm2] of one GLE, R in GV."""
    g1, r1, j2, g2, r2, _rb, _d = K2021_GLE[gle]
    _g0, _r0, rb, j1 = k2021_band_params(g1, r1, j2, g2, r2)
    if r_gv < rb:
        return j1 * r_gv ** (-g1) * math.exp(-r_gv / r1)
    tail = 0.0 if r2 == math.inf else r_gv / r2
    return j2 * r_gv ** (-g2) * math.exp(-tail)


def k2021_integral(event, E_MeV):
    """Design-event (summed GLEs) proton fluence above kinetic energy E [/cm2]."""
    if event not in SPE_EVENT_GLES:
        raise ValueError("unknown SPE event %r; choose from %s"
                         % (event, sorted(SPE_EVENT_GLES)))
    r = _proton_rigidity_MV(E_MeV) / 1000.0
    return sum(k2021_gle_integral(r, g) for g in SPE_EVENT_GLES[event])


def k2021_dNdE(event, E_MeV):
    """Design-event differential fluence dN/dE [/cm2/MeV] = -dF/dR * dR/dE.
    Per Band segment d ln F / dR = -gamma/R - 1/Rx; dR[GV]/dE = (E+mp)/(1000 R[MV])."""
    r_mv = _proton_rigidity_MV(E_MeV)
    r = r_mv / 1000.0
    out = 0.0
    for gle in SPE_EVENT_GLES[event]:
        g1, r1, j2, g2, r2, _rb, _d = K2021_GLE[gle]
        rb = k2021_band_params(g1, r1, j2, g2, r2)[2]
        F = k2021_gle_integral(r, gle)
        if r < rb:
            dlog = g1 / r + 1.0 / r1
        else:
            dlog = g2 / r + (0.0 if r2 == math.inf else 1.0 / r2)
        out += F * dlog
    return out * (E_MeV + E0_PROTON) / (1000.0 * r_mv)


def k2021_fit_accuracy(event):
    """Largest quoted K2021 fit accuracy Delta [%] among the event's GLEs."""
    return max(K2021_GLE[g][6] for g in SPE_EVENT_GLES[event])


def spe_spectrum_label(event, spectrum=SPE_SPECTRUM_DEFAULT, r0_MV=None, e0_MeV=None):
    """Short human label of the spectrum a scenario uses."""
    if e0_MeV is not None:
        return f"legacy exp-in-energy, E0 {e0_MeV:g} MeV"
    if spectrum == "king" or r0_MV is not None:
        r0 = r0_MV if r0_MV is not None else SPE_EVENTS[event][0]
        return f"legacy King exp-in-rigidity, R0 {r0:.0f} MV"
    gles = "+".join(str(g) for g in SPE_EVENT_GLES[event])
    return f"Koldobskiy et al. 2021 Band fit (GLE {gles})"


SPE_EMAX_MEV = {"k2021": 2.0e4, "king": 3.0e3}   # source band top per model


def spe_spectrum(event="aug1972", emin=10.0, emax=None, n=SPECTRUM_POINTS,
                 r0_MV=None, e0_MeV=None, spectrum=SPE_SPECTRUM_DEFAULT):
    """Worst-case (solar-maximum) SPE proton spectrum on a log energy grid.

    Default model: the event's Koldobskiy et al. 2021 modified Band fit (k2021_dNdE).
    spectrum="king" (or an explicit `r0_MV`) gives the LEGACY King exp-in-rigidity
    form dN/dE ~ exp(-R/R0)*(E+mp)/R; `e0_MeV` the older exp-in-ENERGY placeholder.

    Returns (energies_MeV, weights) with weights = relative dN/dE peak-scaled to
    1.0 (the SHAPE only, as TOPAS renormalises).  The event's absolute integral
    fluence is spe_integral_fluence(); it is deliberately NOT folded into these
    weights.  The band runs emin..emax; emax defaults to 20 GeV for K2021 (the
    Feb-1956 hard tail carries ~7e6 /cm2 above 1 GeV; 20 GeV is the top of the
    SPE depth kernel) and to the historical 3 GeV for the legacy forms."""
    if spectrum not in SPE_SPECTRUM_MODELS:
        raise ValueError("unknown SPE spectrum %r; choose from %s"
                         % (spectrum, SPE_SPECTRUM_MODELS))
    legacy = spectrum == "king" or r0_MV is not None or e0_MeV is not None
    if emax is None:
        emax = SPE_EMAX_MEV["king" if legacy else "k2021"]
    if event not in SPE_EVENTS and r0_MV is None and e0_MeV is None:
        raise ValueError("unknown SPE event %r; choose from %s"
                         % (event, sorted(SPE_EVENTS)))
    energies = [emin * (emax / emin) ** (k / (n - 1)) for k in range(n)]
    if e0_MeV is not None:                        # legacy exponential-in-energy
        weights = [math.exp(-E / e0_MeV) for E in energies]
    elif spectrum == "king" or r0_MV is not None:   # legacy King
        r0 = r0_MV if r0_MV is not None else SPE_EVENTS[event][0]
        weights = []
        for E in energies:
            R = _proton_rigidity_MV(E)
            weights.append(math.exp(-R / r0) * (E + E0_PROTON) / R)
    else:
        weights = [k2021_dNdE(event, E) for E in energies]
    wmax = max(weights)
    return energies, [w / wmax for w in weights]


def spe_integral_fluence(event="aug1972", spectrum=SPE_SPECTRUM_DEFAULT):
    """Integral free-space proton fluence above 30 MeV (cm^-2) for a design event:
    the K2021 value by default, the legacy King anchor for spectrum="king".  The
    spectrum SHAPE from spe_spectrum() is peak-scaled and carries no absolute
    fluence."""
    if spectrum == "king":
        return SPE_EVENTS[event][1]
    return k2021_integral(event, 30.0)


# --------------------------------------------------------------------------
# Parameter-block emitters
# --------------------------------------------------------------------------
def _fmt_vec(values, fmt="{:.6g}"):
    return " ".join(fmt.format(v) for v in values)


def _spectrum_block(tag, energies, weights, fmt="{:.6g}"):
    n = len(energies)
    return [
        f'    s:So/{tag}/BeamEnergySpectrumType    = "Continuous"',
        f'    dv:So/{tag}/BeamEnergySpectrumValues  = {n} {_fmt_vec(energies, fmt)} MeV',
        f'    uv:So/{tag}/BeamEnergySpectrumWeights = {n} {_fmt_vec(weights, fmt)}',
    ]


def _ring_groups(idx, phi_deg, theta_deg, prefix):
    """Nested Azi(RotZ)->Aim(RotY)->Src(TransZ,RotX=180) firing inward."""
    az, aim, src = f"{prefix}Azi{idx}", f"{prefix}Aim{idx}", f"{prefix}Src{idx}"
    return [
        f'    s:Ge/{az}/Type   = "Group"',
        f'    s:Ge/{az}/Parent = "World"',
        f'    d:Ge/{az}/RotZ   = {phi_deg:.4f} deg',
        f'    s:Ge/{aim}/Type   = "Group"',
        f'    s:Ge/{aim}/Parent = "{az}"',
        f'    d:Ge/{aim}/RotY   = {theta_deg:.4f} deg',
        f'    s:Ge/{src}/Type   = "Group"',
        f'    s:Ge/{src}/Parent = "{aim}"',
        f'    d:Ge/{src}/TransZ = Ge/BeamRadius cm',
        f'    d:Ge/{src}/RotX   = 180.0 deg',
    ], src


def bias_weights(disc_radius, bias_radius, fraction):
    """(w_inside, w_outside) of the WeightedDiscBeam mixture
    q = (1-f) U(disc) + f U(shadow circle); w = p_true/q. Mirrors the C++."""
    f = float(fraction)
    if f == 0.0:
        return 1.0, 1.0
    ratio = (float(disc_radius) / float(bias_radius)) ** 2
    return 1.0 / ((1.0 - f) + f * ratio), 1.0 / (1.0 - f)


def validate_bias(bias, beam_spot):
    """Check (target_z_cm, radius_cm, fraction). The shadow of a target on the z
    axis sits at most |target_z| off the disc centre (any zenith), so require
    |z| + r_b <= disc radius -- the generator re-checks the exact projection."""
    tz, rb, f = (float(v) for v in bias)
    if not 0.0 <= f < 1.0:
        raise ValueError(f"bias fraction must be in [0, 1), got {f:g}")
    if f > 0.0 and not 0.0 < rb <= beam_spot:
        raise ValueError(f"bias radius must be in (0, beam_spot={beam_spot:g}] cm, got {rb:g}")
    if f > 0.0 and abs(tz) + rb > beam_spot:
        raise ValueError(f"bias shadow (|z|={abs(tz):g} + r_b={rb:g} cm) can leave the "
                         f"{beam_spot:g} cm disc")
    return tz, rb, f


def _open_sin2(horizon_deg=0.0):
    """sin^2 of the largest open zenith (cos^2 alpha); exactly 1.0 at alpha=0."""
    open_sky_fraction(horizon_deg)                      # validates the range
    return 1.0 if horizon_deg == 0 else math.cos(math.radians(horizon_deg)) ** 2


def ring_band_shares(rings, horizon_deg=0.0):
    """Solid-angle share of each sin²-band [asin√(r c/R), asin√((r+1) c/R)] of the
    open sky, c = cos²(horizon) (c = 1: the full upper hemisphere):
    ΔΩ_r / Ω_open, normalised to sum to 1."""
    c = _open_sin2(horizon_deg)
    raw = [math.sqrt(1.0 - r * c / rings) - math.sqrt(1.0 - (r + 1) * c / rings)
           for r in range(rings)]
    if c == 1.0:
        return raw                                      # unchanged legacy arithmetic
    tot = sum(raw)
    return [w / tot for w in raw]


def ring_zenith_deg(r, rings, horizon_deg=0.0):
    """Representative zenith of open-sky band r (sin² area midpoint)."""
    return math.degrees(math.asin(math.sqrt((r + 0.5) / rings * _open_sin2(horizon_deg))))


def lower_band_raw(rings, moon_block=0.0):
    """Raw solid angle / 2 pi of the lower (below-horizon) bands, equally spaced
    in sin^2(nadir) over [sin^2 beta, 1]; they sum to cos(beta) = 1 - 2 f."""
    s0 = math.sin(math.radians(moon_block_halfangle_deg(moon_block))) ** 2
    edges = [s0 + r * (1.0 - s0) / rings for r in range(rings + 1)]
    return [math.sqrt(1.0 - a) - math.sqrt(1.0 - b) for a, b in zip(edges, edges[1:])]


def lower_ring_zenith_deg(r, rings, moon_block=0.0):
    """Representative zenith (> 90 deg) of lower band r (sin^2 area midpoint)."""
    s0 = math.sin(math.radians(moon_block_halfangle_deg(moon_block))) ** 2
    return 180.0 - math.degrees(math.asin(math.sqrt(s0 + (r + 0.5) * (1.0 - s0) / rings)))


def full_sky_band_shares(rings, moon_block=0.0):
    """Shares of the 2*rings bands (upper, then lower) of the open 4 pi sky."""
    raw = ring_band_shares(rings, 0.0) + lower_band_raw(rings, moon_block)
    tot = sum(raw)
    return [w / tot for w in raw]


def ring_histories(rings, azimuth, histories, scheme="solidangle", horizon_deg=0.0,
                   sky="upper", moon_block=0.0):
    """Histories per source, as [ring][azimuth]. "equal" (legacy) = `histories`
    each. "solidangle" (default) = ring r gets share_r of the SAME total
    rings*azimuth*histories, split exactly by largest remainder (first over
    rings, then over that ring's azimuth sources), so the total is preserved."""
    if scheme not in RING_WEIGHT_SCHEMES:
        raise ValueError(f"ring weighting must be one of {RING_WEIGHT_SCHEMES}, got {scheme!r}")
    if moon_block and sky != "full":
        raise ValueError("moon_block needs sky='full'")
    if scheme == "equal":
        if horizon_deg:
            raise ValueError("a horizon mask needs ring_weights='solidangle' "
                             "(the legacy 'equal' scheme is not an isotropic sky)")
        if sky != "upper":
            raise ValueError("a full-sphere sky needs ring_weights='solidangle'")
        return [[histories] * azimuth for _ in range(rings)]

    def split(total, shares):
        raw = [total * w for w in shares]
        out = [int(math.floor(x)) for x in raw]
        order = sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)
        for i in order[: total - sum(out)]:
            out[i] += 1
        return out

    if sky not in SKY_MODES:
        raise ValueError(f"sky must be one of {SKY_MODES}, got {sky!r}")
    if sky == "full":
        if horizon_deg:
            raise ValueError("a horizon mask is a surface option; not with sky='full'")
        shares = full_sky_band_shares(rings, moon_block)     # 2*rings bands
    else:
        if moon_block:
            raise ValueError("moon_block needs sky='full'")
        shares = ring_band_shares(rings, horizon_deg)
    per_ring = split(rings * azimuth * histories, shares)
    return [split(n, [1.0 / azimuth] * azimuth) for n in per_ring]


def gcr_block(rings, azimuth, phi_MV, histories, particle="proton",
              beam_radius=1400.0, beam_spot=900.0, ion_z=1, ion_a=1,
              strata=1, stratum=0, bias=None, ring_weights=None, horizon_deg=0.0,
              sky="upper", moon_block=0.0):
    """GCR hemisphere of parallel-ray discs.

    bias=None emits TOPAS "Beam" discs (the validated default, unchanged).
    bias=(target_z_cm, radius_cm, fraction) emits the WeightedDiscBeam extension
    instead: the same disc, spectrum and direction, but a fraction of each
    source's histories start inside the target's shadow circle and every primary
    carries the compensating weight p_true/q (unbiased; see
    ~/topas_extensions/WeightedDiscBeam.cc). The target is a world point on the
    z axis (the crew phantom centre). Position/size only -- target-blind.

    horizon_deg > 0 masks the sky below that elevation (see open_sky_fraction);
    0 (default) emits the unchanged full-hemisphere source.

    sky="full" (orbit) adds `rings` mirrored lower bands (zenith > 90 deg) with a
    Moon cone of fraction `moon_block` of 4 pi removed about nadir; same total
    histories, 2*rings*azimuth sources. sky="upper" (default) is byte-identical."""
    if bias is not None:
        bias = validate_bias(bias, beam_spot)
    ring_weights = GCR_RING_WEIGHTS if ring_weights is None else ring_weights
    hist = ring_histories(rings, azimuth, histories, ring_weights, horizon_deg,
                          sky, moon_block)
    full = sky == "full"
    energies, weights = gcr_spectrum(phi_MV, z=ion_z, a=ion_a)
    fmt = "{:.6g}"
    strat_note = []
    if strata > 1:
        p_k = stratum_fractions(energies, weights, strata)[stratum]
        energies, weights = stratum_spectrum(energies, weights, strata, stratum)
        fmt = STRATUM_FMT
        strat_note = [f"#   ENERGY STRATUM {stratum + 1}/{strata}: "
                      f"{energies[0]:.6g}-{energies[-1]:.6g} MeV total KE, "
                      f"p_k={p_k:.6g} (recombined in lunarsim.jobs)"]
    lines = [
        "# ==========================================================",
        ("# GCR primary source -- isotropic FULL SPHERE (orbit)" if full else
         "# GCR primary source -- isotropic upper hemisphere"),
        f"#   mode=GCR  rings={rings}  azimuth={azimuth}  phi={phi_MV} MV",
        f"#   particle={particle} (Z={ion_z} A={ion_a})  histories/source={histories} (mean)",
        *strat_note,
        *([f"#   POSITION BIAS: WeightedDiscBeam target z={bias[0]:g} cm  "
           f"r_b={bias[1]:g} cm  f={bias[2]:g}  (weights "
           f"in={bias_weights(beam_spot, bias[1], bias[2])[0]:.6g} "
           f"out={bias_weights(beam_spot, bias[1], bias[2])[1]:.6g})"]
          if bias is not None else []),
        "#   Rings are equally spaced in sin^2(theta); histories/source as below.",
        (f"#   RING WEIGHTS: solidangle (histories/ring {[sum(h) for h in hist]}, "
         f"∝ band solid angle = isotropic sky)"
         if ring_weights == "solidangle" else
         "#   RING WEIGHTS: equal (LEGACY pre-2026-11-15: cos(theta)-weighted sky)"),
        *([f"#   HORIZON MASK: elevation {horizon_deg:g} deg, open sky f_open="
           f"{open_sky_fraction(horizon_deg):.6g} of 2pi (rings span zenith 0-"
           f"{90.0 - horizon_deg:g} deg; dosimetry multiplies by f_open)"]
          if horizon_deg else []),
        *([f"#   FULL SKY: {rings} upper + {rings} lower rings; Moon cone f={moon_block:.6g} "
           f"of 4pi (half-angle {moon_block_halfangle_deg(moon_block):.4g} deg about nadir); "
           f"dosimetry multiplies by 2(1-f)={full_sky_factor(moon_block):.6g}"]
          if full else []),
        "# ==========================================================",
        "",
        "# Beam geometry (self-contained so this file is includeable as-is).",
        "# An included file cannot resolve chained references to parameters",
        "# defined in the host, so BeamRadius/BeamSpot are defined here.",
        f"d:Ge/BeamRadius = {beam_radius:.1f} cm   # sky-dome radius (source distance)",
        f"d:So/BeamSpot   = {beam_spot:.1f} cm   # per-source disc radius (illuminated footprint)",
        "",
    ]
    idx = 0
    for r in range(2 * rings if full else rings):
        # representative zenith of band [sqrt(r/R), sqrt((r+1)/R)] in sin^2
        theta = (ring_zenith_deg(r, rings, horizon_deg) if r < rings else
                 lower_ring_zenith_deg(r - rings, rings, moon_block))
        for a in range(azimuth):
            phi = a * 360.0 / azimuth
            tag = f"GCR{idx}"
            grp, src = _ring_groups(idx, phi, theta, "G")
            lines += grp
            lines += [
                f'    s:So/{tag}/Type      = "{"Beam" if bias is None else "WeightedDiscBeam"}"',
                f'    s:So/{tag}/Component = "{src}"',
                f'    s:So/{tag}/BeamParticle = "{particle}"',
            ]
            lines += _spectrum_block(tag, energies, weights, fmt)
            if bias is not None:
                lines += [
                    f'    d:So/{tag}/DiscRadius     = So/BeamSpot cm',
                    f'    d:So/{tag}/BiasTargetZ    = {bias[0]:.6g} cm',
                    f'    d:So/{tag}/BiasRadius     = {bias[1]:.6g} cm',
                    f'    u:So/{tag}/BiasFraction   = {bias[2]:.6g}',
                    f'    i:So/{tag}/NumberOfHistoriesInRun   = {hist[r][a]}',
                    "",
                ]
                idx += 1
                continue
            lines += [
                f'    s:So/{tag}/BeamPositionDistribution = "Flat"',
                f'    s:So/{tag}/BeamPositionCutoffShape  = "Ellipse"',
                f'    d:So/{tag}/BeamPositionCutoffX      = So/BeamSpot cm',
                f'    d:So/{tag}/BeamPositionCutoffY      = So/BeamSpot cm',
                f'    s:So/{tag}/BeamAngularDistribution  = "None"',
                f'    i:So/{tag}/NumberOfHistoriesInRun   = {hist[r][a]}',
                "",
            ]
            idx += 1
    lines.insert(0, f"# total sources: {(2 if full else 1) * rings * azimuth}")
    return "\n".join(lines)


def spe_block(zenith, azimuth_deg, cone_deg, histories, event="aug1972",
              particle="proton", beam_radius=1400.0, beam_spot=900.0,
              r0_MV=None, e0_MeV=None, spectrum=SPE_SPECTRUM_DEFAULT):
    energies, weights = spe_spectrum(event, r0_MV=r0_MV, e0_MeV=e0_MeV,
                                     spectrum=spectrum)
    model = f"event={event}  " + spe_spectrum_label(event, spectrum, r0_MV, e0_MeV)
    if e0_MeV is None:
        legacy = spectrum == "king" or r0_MV is not None
        model += (f"  phi(>30MeV)="
                  f"{spe_integral_fluence(event, 'king' if legacy else 'k2021'):.3g} /cm2")
    lines = [
        "# ==========================================================",
        "# SPE primary source -- directional cone from the Sun (SOLAR MAX)",
        f"#   look-direction zenith={zenith} deg  azimuth={azimuth_deg} deg",
        f"#   cone half-angle={cone_deg} deg  histories={histories}",
        f"#   spectrum: {model}",
        "#   NOT omnidirectional: a solar event arrives as a beam/cone.",
        "# ==========================================================",
        "",
        "# Beam geometry (self-contained so this file is includeable as-is).",
        f"d:Ge/BeamRadius = {beam_radius:.1f} cm   # sky-dome radius (source distance)",
        f"d:So/BeamSpot   = {beam_spot:.1f} cm   # per-source disc radius (illuminated footprint)",
        "",
    ]
    grp, src = _ring_groups(0, azimuth_deg, zenith, "S")
    lines += grp
    tag = "SPE0"
    lines += [
        f'    s:So/{tag}/Type      = "Beam"',
        f'    s:So/{tag}/Component = "{src}"',
        f'    s:So/{tag}/BeamParticle = "{particle}"',
    ]
    lines += _spectrum_block(tag, energies, weights)
    lines += [
        f'    s:So/{tag}/BeamPositionDistribution = "Flat"',
        f'    s:So/{tag}/BeamPositionCutoffShape  = "Ellipse"',
        f'    d:So/{tag}/BeamPositionCutoffX      = So/BeamSpot cm',
        f'    d:So/{tag}/BeamPositionCutoffY      = So/BeamSpot cm',
        # finite angular spread = the cone
        f'    s:So/{tag}/BeamAngularDistribution  = "Gaussian"',
        f'    d:So/{tag}/BeamAngularCutoffX       = {cone_deg:.3f} deg',
        f'    d:So/{tag}/BeamAngularCutoffY       = {cone_deg:.3f} deg',
        f'    d:So/{tag}/BeamAngularSpreadX       = {cone_deg / 2.0:.3f} deg',
        f'    d:So/{tag}/BeamAngularSpreadY       = {cone_deg / 2.0:.3f} deg',
        f'    i:So/{tag}/NumberOfHistoriesInRun   = {histories}',
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Standalone demo wrapper (minimal world + regolith + fluence scorer)
# --------------------------------------------------------------------------
def standalone_header():
    return """# Auto-generated standalone test for the GCR/SPE source module.
# Minimal geometry to validate the source: a regolith slab + a fluence scorer.
# (Full 4-layer Apollo-17 regolith and FTFP_BERT_HP tuning are step #2.)

i:Ts/Seed            = 1
i:Ts/ShowHistoryCountAtInterval = 200
b:Ts/PauseBeforeQuit = "false"
Ph/Default/Modules = 1 "g4em-standard_opt3"
s:Ph/ListName = "Default"
# Recommended production list (needs G4NDL high-precision neutron data):
# s:Ph/ListName = "FTFP_BERT_HP"

d:Ge/World/HLX = 12.0 m
d:Ge/World/HLY = 12.0 m
d:Ge/World/HLZ = 12.0 m
s:Ge/World/Material = "Vacuum"
b:Ge/World/Invisible = "true"

# (BeamRadius / BeamSpot are defined by the source block appended below.)

# target: simple silica regolith slab (top at z=0)
s:Ge/Regolith/Type     = "TsBox"
s:Ge/Regolith/Parent   = "World"
s:Ge/Regolith/Material  = "G4_SILICON_DIOXIDE"
d:Ge/Regolith/HLX = 400.0 cm
d:Ge/Regolith/HLY = 400.0 cm
d:Ge/Regolith/HLZ = 150.0 cm
d:Ge/Regolith/TransZ = -150.0 cm

# fluence scorer just under the surface
s:Sc/SurfaceFluence/Quantity   = "Fluence"
s:Sc/SurfaceFluence/Component  = "Regolith"
s:Sc/SurfaceFluence/OutputFile = "gcr_demo_fluence"
s:Sc/SurfaceFluence/OutputType = "csv"
s:Sc/SurfaceFluence/IfOutputFileAlreadyExists = "Overwrite"

"""


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["gcr", "spe"], default="gcr")
    p.add_argument("--rings", type=int, default=5)
    p.add_argument("--azimuth", type=int, default=8)
    p.add_argument("--phi", type=float, default=400.0, help="modulation potential (MV); low=solar min=worst case")
    p.add_argument("--histories", type=int, default=25, help="histories per source")
    p.add_argument("--particle", default="proton")
    p.add_argument("--ion-z", type=int, default=1, help="ion charge Z (per-nucleon spectrum modulation)")
    p.add_argument("--ion-a", type=int, default=1, help="ion mass number A (per-nucleon spectrum modulation)")
    p.add_argument("--spe-zenith", type=float, default=45.0)
    p.add_argument("--spe-azimuth", type=float, default=0.0)
    p.add_argument("--spe-cone", type=float, default=20.0, help="cone half-angle (deg)")
    p.add_argument("--spe-event", choices=sorted(SPE_EVENTS), default="aug1972",
                   help="worst-case (solar-max) design event; default aug1972 (canonical crewed worst case)")
    p.add_argument("--spe-r0", type=float, default=None,
                   help="LEGACY King override: characteristic rigidity R0 (MV); implies --spe-spectrum king")
    p.add_argument("--spe-spectrum", choices=SPE_SPECTRUM_MODELS, default=SPE_SPECTRUM_DEFAULT,
                   help="SPE spectrum model: k2021 (Koldobskiy et al. 2021 GLE Band fit, default) "
                        "or king (legacy exp-in-rigidity)")
    p.add_argument("--spe-e0", type=float, default=None,
                   help="LEGACY exp-in-ENERGY e-fold (MeV); not physical, overrides the rigidity model")
    p.add_argument("--beam-radius", type=float, default=1400.0, help="sky-dome source distance (cm)")
    p.add_argument("--beam-spot", type=float, default=900.0, help="per-source disc radius (cm); should cover the habitat footprint")
    p.add_argument("--strata", type=int, default=1,
                   help="split the GCR spectrum into K energy bands (flood variance reduction)")
    p.add_argument("--stratum", type=int, default=0, help="0-based band to emit (with --strata)")
    p.add_argument("--bias-fraction", type=float, default=None,
                   help="position-bias fraction f in (0,1): emit WeightedDiscBeam discs "
                        "(needs the extension build); omit for plain Beam")
    p.add_argument("--bias-target-z", type=float, default=100.0,
                   help="bias target centre z (cm, world; crew phantom centre)")
    p.add_argument("--bias-radius", type=float, default=60.0,
                   help="shadow-circle radius (cm) = phantom radius + margin")
    p.add_argument("--ring-weights", choices=RING_WEIGHT_SCHEMES, default=None,
                   help="history share per zenith ring (default: $LUNARSIM_GCR_RING_WEIGHTS "
                        "or 'solidangle' = isotropic sky); 'equal' = legacy pre-2026-11-15")
    p.add_argument("--horizon", type=float, default=0.0,
                   help="horizon-mask elevation (deg): terrain blocks the sky below it "
                        "(GCR only; 0 = open flat plain, default)")
    p.add_argument("--sky", choices=SKY_MODES, default="upper",
                   help="GCR sky: 'upper' = surface hemisphere (default); 'full' = 4pi orbit sky")
    p.add_argument("--moon-block", type=float, default=0.0,
                   help="with --sky full: fraction of 4pi blocked by the Moon about nadir "
                        "(NRHO orbit-average ~0.0015; 100 km LLO ~0.337)")
    p.add_argument("--standalone", action="store_true", help="emit a full runnable test file")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.mode != "gcr" and (args.sky != "upper" or args.moon_block):
        p.error("--sky/--moon-block apply to --mode gcr only (the SPE beam has its own "
                "sky fraction in dosimetry)")

    if args.mode == "gcr":
        body = gcr_block(args.rings, args.azimuth, args.phi, args.histories,
                         args.particle, args.beam_radius, args.beam_spot,
                         ion_z=args.ion_z, ion_a=args.ion_a,
                         strata=args.strata, stratum=args.stratum,
                         bias=(None if args.bias_fraction is None else
                               (args.bias_target_z, args.bias_radius, args.bias_fraction)),
                         ring_weights=args.ring_weights, horizon_deg=args.horizon,
                         sky=args.sky, moon_block=args.moon_block)
        default_out = "gcr_source.txt"
    else:
        body = spe_block(args.spe_zenith, args.spe_azimuth, args.spe_cone,
                         args.histories, args.spe_event, args.particle,
                         args.beam_radius, args.beam_spot,
                         r0_MV=args.spe_r0, e0_MeV=args.spe_e0,
                         spectrum=args.spe_spectrum)
        default_out = "spe_source.txt"

    text = (standalone_header() + body + "\n") if args.standalone else (body + "\n")
    out = args.out or default_out
    with open(out, "w") as f:
        f.write(text)
    nsrc = ((2 if args.sky == "full" else 1) * args.rings * args.azimuth
            if args.mode == "gcr" else 1)
    print(f"wrote {out}  (mode={args.mode}, sources={nsrc})")


if __name__ == "__main__":
    main()
