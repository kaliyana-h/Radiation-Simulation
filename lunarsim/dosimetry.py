"""Dosimetry: turn a TOPAS run's per-primary absorbed dose into a physical
crew dose and a safety verdict -- the workshop's "how safe is my design?" answer.

The normalisation is self-consistent and reuses the source's own physics:

  * A TOPAS run fires N_sim simulated primaries and reports an absorbed dose
    D_sim (Gy) in the phantom and a *scalar* fluence F_sim (/cm^2) on the
    OuterShell (track-length / volume -- the same quantity for sim and reality).
  * The real lunar-surface GCR proton field has a scalar fluence rate
    Phi_real (/cm^2/s), obtained by integrating the *same* force-field-modulated
    LIS spectrum that make_source.py builds the beam from, over energy and over
    the unobstructed upper hemisphere (2*pi sr).
  * Because both fluences are measured identically and the source reproduces the
    real angular distribution, the dose scales linearly with fluence:

        dose_rate = D_sim * Phi_real / F_sim      [Gy/s]

So the absolute scale comes entirely from the GCR flux model -- the simulation
only has to get the *shielding response* (dose per unit incident fluence) right,
which is exactly what a Monte Carlo through the wall is good at.

Equivalent (effective) dose uses a single mean field quality factor Q to map
Gy -> Sv. That is an approximation pending the per-particle dose split (a
ParentID/particle TsVFilter -- project priority #2/#3); the secondary neutron
component carries a much higher w_R, so a single Q is documented as a placeholder
and exposed as a tunable.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import functools
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .bridge import RunResult, MAKE_SOURCE, SPEScenario, DEFAULT_BEAM_SPOT_CM
from .geometry import _outer_gauge_radius, _OUTER_GAUGE_FIXED_CM, _enclosing_radius_cm


def _gauge_corr(spec) -> float:
    """1/R^2 correction that restores fluence_outside to the fixed-gauge reference.

    OUTER_GAUGE_ANCHOR_CAL is pinned to the 3 m dome, whose OuterShell sits at
    exactly _OUTER_GAUGE_FIXED_CM. An oversized design grows the gauge
    (geometry._outer_gauge_radius) so it clears the walls instead of overlapping
    them; scalar fluence ~ N/area ~ 1/R^2, so fluence_outside then reads low by
    (rg/800)^2 and the normalised dose (dose ~ 1/fluence_outside) is inflated by
    the same factor. Multiplying by (800/rg)^2 undoes it, putting every design on
    the one source gauge the calibration assumes. It is exactly 1.0 whenever the
    gauge stays at the fixed radius (every design up to the workshop envelope,
    including the 3 m anchor) so CAL is untouched; it only bites the oversized
    designs whose gauge had to grow (e.g. tall cylinders). See memory
    [[outer-fluence-gauge-fix]]."""
    return (_OUTER_GAUGE_FIXED_CM / _outer_gauge_radius(spec)) ** 2


# Size-envelope guard (GCR outer gauge). The fixed 880 cm gauge -- and the +-4%
# cross-shape invariance the whole dose calibration rests on -- was validated only
# for designs that FIT inside it, i.e. gauge_corr == 1.0 (enclosing corner ~< 860 cm).
# An oversized design grows the gauge, dropping gauge_corr below 1.0. The 1/R^2
# correction (_gauge_corr) still restores the anchor, so the number is not wrong --
# but it now EXTRAPOLATES past the validated envelope, which deserves a caveat. These
# thresholds grade that extrapolation for the GUI, exactly as _spe_kernel_calibrated
# flags off-calibration walls on the shielding side. NB this flags the NORMALISATION
# extrapolation; a design that also pokes past the 900 cm illuminated footprint is
# physically under-sampled and is flagged separately by beam_footprint_flag.
GAUGE_CORR_MILD = 0.9      # <- gauge grew a little (enclosing corner ~> 908 cm)
GAUGE_CORR_STRONG = 0.7    # <- gauge grew a lot; treat the number as indicative


def gauge_size_flag(spec) -> str:
    """Envelope status of a design's GCR outer-gauge normalisation.

    'ok'     gauge at the fixed radius (gauge_corr ~ 1.0); inside the validated
             envelope, absolute dose is trustworthy.
    'mild'   gauge grew a little (gauge_corr in [0.7, 0.9)); the oversized design
             is a mild extrapolation -- treat the absolute number as slightly soft.
    'strong' gauge grew a lot (gauge_corr < 0.7); treat the number as indicative
             and anchor it against a <=6 m version of the same wall.
    """
    gc = _gauge_corr(spec)
    if gc >= GAUGE_CORR_MILD:
        return "ok"
    if gc >= GAUGE_CORR_STRONG:
        return "mild"
    return "strong"


# Illuminated-footprint guard (physics, not normalisation). Every GCR source disc is
# a parallel beam of finite radius DEFAULT_BEAM_SPOT_CM (900 cm) -- the lit footprint
# on the sky-dome. A habitat whose farthest solid corner exceeds that radius pokes
# outside the illuminated field: part of the wall receives NO primaries from the
# grazing directions, so the crew dose is physically UNDER-sampled. This is a
# different failure from gauge_size_flag: _gauge_corr rescales the normalisation but
# cannot conjure primaries that were never launched, so this cannot be corrected away
# -- only flagged. Threshold left of the hard 900 cm edge so a design brushing the
# rim is caught before it silently loses flux. Feeds a GUI banner (never a hard block:
# the run still produces a conservative-leaning lower bound the students can see).
BEAM_FOOTPRINT_MARGIN_CM = 30.0      # amber band just inside the 900 cm rim


def beam_footprint_flag(spec) -> str:
    """Whether a design fits inside the 900 cm illuminated GCR footprint.

    'ok'      enclosing corner comfortably inside the lit disc -- fully sampled.
    'marginal' within BEAM_FOOTPRINT_MARGIN_CM of the 900 cm rim; grazing directions
               start to clip, dose begins to read low. Trust it as a lower bound.
    'over'    enclosing corner beyond 900 cm; the wall extends past the illuminated
               field and the dose is under-sampled (biased low). Shrink the design or
               widen the source (bridge.DEFAULT_BEAM_SPOT_CM) and re-anchor.
    """
    enc = _enclosing_radius_cm(spec)
    if enc <= DEFAULT_BEAM_SPOT_CM - BEAM_FOOTPRINT_MARGIN_CM:
        return "ok"
    if enc <= DEFAULT_BEAM_SPOT_CM:
        return "marginal"
    return "over"

E0_PROTON = 938.272            # MeV, proton rest energy
SECONDS_PER_DAY = 86_400.0
DAYS_PER_YEAR = 365.0

# --- GCR flux absolute calibration ---------------------------------------
# The bare Usoskin-2005 LIS integral (2*pi upper hemisphere, >=10 MeV/nuc, phi=400 MV)
# yields ~6.4 protons/cm^2/s, i.e. a ~12.8/cm^2/s 4*pi-equivalent -- about 3.2x the
# canonical solar-minimum omnidirectional GCR proton flux of ~4/cm^2/s. On the lunar
# surface the Moon blocks the lower hemisphere, so the incident scalar fluence the
# habitat actually sees is ~half the free-space 4*pi value: ~2 protons/cm^2/s. We
# calibrate the whole spectrum to that reference at phi=400 MV; the factor (~0.31) is
# energy- and species-independent, so it rescales the absolute dose without touching
# the spectral shape, the per-species ratios, or the simulated transport. This is the
# single lever that brings absorbed dose and dose-equivalent into the measured
# lunar-surface range (see git history / the dose-calibration investigation).
#
# The pin applies ONLY to the legacy proton-clone model ('none'). Under the Matthiae
# models ('matthia2013' / 'perelement') the spectrum carries its own absolute
# normalisation (C_I in particles cm^-2 s^-1 sr^-1 (MeV/n)^-1), which reproduces the
# MEASURED PAMELA Dec-2009 solar-minimum proton spectrum to 1.001x over 0.1-48.7 GeV
# (Adriani et al. 2013, ApJ 765:91, Table 1; 0.98-1.05x per bin to 10 GeV), whereas
# this 2.0 pin reads 0.80x of it. So for Matthiae the calibration is just the 2*pi sr
# of the upper hemisphere (see _calibration_factor) -- a measured-input choice, no
# dose target and no CAL refit. Memory [[flood-heavy-abundance-overweight]].
GCR_PROTON_FLUX_REF_2PI = 2.0   # protons/cm^2/s, solar-min lunar surface, phi=400 MV
GCR_CALIB_PHI_MV = 400.0        # reference modulation the calibration is pinned to

# --- Solar-modulation potential uncertainty (headline +/-) -----------------
# Usoskin et al. 2005 (JGR 110, A12108, p.5; paper/Resources "Heliospheric
# modulation of cosmic rays Monthly.pdf"): phi "is reconstructed within the
# accuracy of 50 MV (90% confidence level) after 1964" -> 1 sigma = 50/1.645.
# Caveats: that phi scale is LIS-dependent (ours is mapped to Matthiae W, anchored
# phi 400 -> W 4), and the Matthiae model's own accuracy is not included.
PHI_SIGMA_MV = 50.0 / 1.645
# Flood-MC phi sensitivity, measured, not fitted: PC phi sweep at 54 g/cm2 Al
# (paper/phi_sweep.py, 2026-11-17, post swing-match fix): lining E in mSv/yr.
# The flood cannot be refolded at another phi, so its phi term is the local slope
# of ln E(phi) on this sweep times PHI_SIGMA_MV -- APPROXIMATE (the slope varies
# with shielding; measured only at 54 g/cm2).
PHI_SWEEP_54 = ((400.0, 207.9), (650.0, 159.6), (1100.0, 107.7))


def phi_rel_err_flood(phi_MV: float = GCR_CALIB_PHI_MV,
                      sigma_MV: float = PHI_SIGMA_MV) -> float:
    """Approximate relative dose-equivalent error from a 1-sigma phi error, flood
    engine: |d ln E / d phi| of the sweep segment holding phi (end segments outside
    400-1100 MV) times sigma. At phi 400: 0.00106/MV x 30.4 = 3.2%."""
    pts = PHI_SWEEP_54
    k = 0
    while k < len(pts) - 2 and phi_MV >= pts[k + 1][0]:
        k += 1
    (p0, e0), (p1, e1) = pts[k], pts[k + 1]
    return abs(math.log(e1 / e0) / (p1 - p0)) * sigma_MV


def phi_rel_err_kernel(spec, phi_MV: float = GCR_CALIB_PHI_MV,
                       sigma_MV: float = PHI_SIGMA_MV,
                       orbit: bool = False) -> Optional[float]:
    """Relative effective-dose error from a 1-sigma phi error, thin-wall kernel:
    exact refold at phi +/- sigma, half the spread over the central value. (The
    horizon factor cancels.) The Matthiae W is integer-valued and floors at 0, so
    the lower side of phi 400 is clipped near the deepest-minimum W -- the half
    spread then reflects that physical floor. None if the fold has no dose."""
    e = [fold_gcr_thinwall(spec, p, vacuum=orbit)["E_sv_s"]
         for p in (phi_MV, max(phi_MV - sigma_MV, 0.0), phi_MV + sigma_MV)]
    if e[0] <= 0:
        return None
    return abs(e[1] - e[2]) / (2.0 * e[0])


def headline_rel_err(mc_rel: Optional[float], *others: Optional[float]) -> Optional[float]:
    """Headline +/-: the MC error combined in quadrature with the counted model
    terms (phi for GCR, spectrum fit for SPE). None while the MC error is unknown
    (the GUI then says so rather than printing a model-only bar as complete)."""
    if mc_rel is None:
        return None
    return math.sqrt(mc_rel ** 2 + sum(o ** 2 for o in others if o))
UPPER_HEMISPHERE_SR = 2.0 * math.pi   # Matthiae absolute: intensity -> 2*pi scalar fluence

# --- Outer-gauge re-anchor -----------------------------------------------
# fluence_outside is scored on the OuterShell hemisphere gauge OUTSIDE all walls.
# Every launched primary crosses that shell once heading in (before it reaches the
# habitat), so the crossing count is fixed = primaries launched, and the scalar
# fluence tracklength/volume ~ N/area ~ 1/R^2. The gauge is therefore a pure
# property of the SOURCE, not the habitat -- but only if its radius is the same in
# every run. Sizing it per-design (to hug each shape) made bigger habitats read a
# lower fluence and thus an INFLATED normalised dose: a 1/R^2 artifact that broke
# cross-shape comparison (dome vs cyl vs quonset diverged -47%/-66%). geometry.py
# now pins the gauge to one fixed radius (_OUTER_GAUGE_FIXED_CM), which reads
# shape-invariant to +-3% (dome/cyl/quonset), i.e. a clean normalization constant.
#
# Changing the gauge radius rescales the ABSOLUTE fluence_outside, so the dose
# normalisation (dose ~ 1/fluence_outside) shifts by the same factor. This single
# constant re-anchors it so the 3 m dome reproduces its Chang'E-4-preserving
# absorbed dose (13.2 uGy/h at 22 g/cm^2). Multiplying the absorbed-dose RATE by it
# makes every shape normalise by the same reference incident fluence -> fair
# comparison. Because it scales absorbed dose and dose-eq identically, effective Q
# (a ratio) is untouched.
#
# Derivation (two stages, both 3 m dome, which is fully illuminated at every
# BeamSpot so its physical field is invariant -- only the source tiling changes):
#   Stage 1 (fixed-800 gauge, BeamSpot=500): CAL = 2.8554e-5 / 1.11454e-4 = 0.25620
#     = (fixed R=800 dome fo) / (old per-design-gauge dome fo).
#   Stage 2 (BeamSpot 500 -> 900, 2026-07-27): widening every design's beam disc to
#     a fixed 900 cm so large habitats are fully lit rescales the source density.
#     The 3 m dome's normalised dose (skin/fo) must stay identical, so CAL scales by
#     N_500/N_900 = 1.7933e-7 / 3.9997e-8 = 4.4836.  CAL = 0.25620 * 4.4836 = 1.14867.
#   Stage 3 (gauge 800 -> 880 cm, 2026-08-10): moving the FIXED gauge outward lowers
#     the reference incident fluence by the very 1/R^2 law _gauge_corr already trusts
#     for grown gauges, so CAL scales by (800/880)^2 to hold the 3 m dome's dose
#     EXACTLY constant. This is an internal re-anchor, not a new calibration: every
#     design reads the identical dose it did at 800 (fitting designs keep gauge_corr
#     == 1.0 with the reference simply moved; grown designs cancel algebraically),
#     and the only change is that the mild/strong extrapolation envelope now widens
#     to enclosing corners ~< 908 cm. Purely geometric -- no dose target enters.
# See memory [[outer-fluence-gauge-fix]] and [[gcr-source-module]].
#   Stage 4 (2026-12-19, USER DECISION): CAL -> 1.0. The 0.94932 above preserved a
#     historical 3 m dome dose, not a physical calibration. The geometric gauge
#     ray-trace gives CAL_phys 0.999 +/- 0.026 and the PC per-species measure 0.981
#     +/- 0.031 (2026-11-05), both consistent with 1.0, i.e. no re-anchor: the gauge
#     fluence IS the reference incident fluence. Every flood dose rises x1.0534
#     relative to 0.94932. Chosen on the geometric derivation, not fitted to any dose target;
#     the +/-2.6% derivation uncertainty is carried in the headline band.
OUTER_GAUGE_ANCHOR_CAL_HISTORICAL = 0.25620 * (1.7933e-7 / 3.9997e-8) * (800.0 / 880.0) ** 2   # = 0.94932
OUTER_GAUGE_ANCHOR_CAL = 1.0

# Mean field quality factor for a GCR-dominated field behind modest shielding.
# Literature mean Q for the deep-space/surface GCR field is ~2-6 (rises as
# shielding hardens the secondary neutron component). 3.5 is a defensible
# mid-range default; override per design once the particle split exists.
DEFAULT_QUALITY_FACTOR = 3.5

# An SPE field is protons (plus their secondaries), so its mean quality factor is
# much lower than the HZE-laden GCR field -- close to 1 for the bare beam, a
# little above once the wall breeds secondary neutrons. Used only as a fallback:
# when the LET-weighted ICRP-60 Q(L) scorer is present the effective Q emerges
# from it (H/D), exactly as for GCR.
DEFAULT_SPE_QUALITY_FACTOR = 1.5

# ----------------------------------------------------------------------
# GCR elemental composition (the heavy-ion field, not just protons)
# ----------------------------------------------------------------------
# Protons are ~87% of GCR *by number* but carry only a fraction of the dose:
# alpha particles and the heavy (HZE) ions deposit energy ~ Z^2 per particle, so
# they dominate the dose-equivalent despite their low abundance. Simulating
# protons alone therefore *underestimates* the absolute dose by a large factor.
#
# We represent the full Z=1..28 field by five characteristic ions, each standing
# in for a group of neighbouring elements whose number fluxes are summed into one
# representative abundance (relative to H=1, per nucleon, near solar minimum).
# The spectral SHAPE is the force-field-modulated proton LIS scaled per nucleon
# (the standard first-order "all species share the per-nucleon spectrum" ansatz,
# with species-dependent modulation Phi=(Z/A)*phi); only the integral abundance
# and the ion identity (for transport/fragmentation in the wall) differ. Each
# species is transported in its OWN run and normalised by its OWN real flux, then
# the dose rates are summed -- so the wall's species-dependent shielding and
# fragmentation response is captured, not approximated by a flat scale factor.
#
# Abundances are representative group values (order-of-magnitude); refining them
# (and adding measured heavy-ion LIS spectra) is a documented future upgrade.
GCR_COMPOSITION = [
    # name, TOPAS particle,        Z,  A,   abundance (rel. H), group represented
    ("H",  "proton",             1,  1,  1.0,    "Z=1"),
    ("He", "alpha",              2,  4,  0.105,  "Z=2"),
    ("C",  "GenericIon(6,12)",   6,  12, 0.033,  "Z=3-9  (CNO + light)"),
    ("Si", "GenericIon(14,28)",  14, 28, 0.012,  "Z=10-20 (Ne-Ca)"),
    ("Fe", "GenericIon(26,56)",  26, 56, 0.0020, "Z=21-28 (Fe peak)"),
]

# Reference exposure limits (whole-body effective dose, mSv).
DOSE_LIMITS_MSV = {
    "nasa_30day":  250.0,     # NASA-STD-3001 30-day BFO limit, mGy-Eq (RBE-weighted D)
    "nasa_30day_skin": 1500.0,  # NASA-STD-3001 30-day skin limit, mGy-Eq
    "nasa_annual": 500.0,     # legacy NCRP-132 annual BFO limit; not used for verdicts
    "career":      600.0,     # NASA career limit (3% REID, lower bound)
    "esa_career": 1000.0,     # ESA career limit
}


# ----------------------------------------------------------------------
# GCR integral flux from the source's own spectrum
# ----------------------------------------------------------------------
def _load_make_source():
    """make_source as imported under the ACTIVE GCR model (current_model()). The
    module reads its model env vars once at import, so one instance is cached per
    model (see _make_source_for) -- a model switch needs no cache invalidation."""
    return _make_source_for(current_model())


def _raw_gcr_integral(z: int = 1, a: int = 1, phi_MV: float = 400.0,
                      emin_mev: float = 10.0, emax_mev: Optional[float] = None,
                      n: int = 4000) -> float:
    """Uncalibrated upper-hemisphere scalar fluence rate of ONE GCR species at
    abundance 1.0 (raw LIS-shape integral, before absolute normalization).

    Integrates the force-field-modulated per-nucleon LIS spectrum (proton shape,
    Usoskin 2005, with species modulation Phi=(Z/A)*phi) over per-nucleon energy
    and the 2*pi-sr upper hemisphere. Returns particles /cm^2/s for a species of
    relative abundance 1 -- multiply by the species abundance for its real flux.
    Mirrors make_source.gcr_spectrum so the simulated and real spectra match.

    This is the bare model integral; callers should use _gcr_integral, which
    applies the absolute flux calibration (see _calibration_factor)."""
    ms = _load_make_source()
    if emax_mev is None:
        emax_mev = ms.GCR_EMAX_PER_NUC   # shared per-nucleon ceiling (matches source)
    # Per-element Matthiae model: when active, the raw integral for this species is
    # its group's Matthiae spectrum, normalized so its full-range read equals the
    # Matthiae PROTON full-range read (an absolute intensity, /cm^2/s/sr). With the
    # group abundance applied by the caller, every species lands at its absolute
    # Matthiae flux once _calibration_factor supplies the 2*pi sr. Mirrors make_source
    # so the simulated beam spectrum and the flux normalization move together.
    _pe = getattr(ms, "GCR_PERELEMENT", "none")
    if _pe == "matthia2013":
        return ms.mattia_norm_integral(z, phi_MV, emin_mev, emax_mev, n)
    # Per-ELEMENT model: each species is a single element (z=6/14/26 are NOT band
    # reps here), so the raw integral is its own single-element Matthiae spectrum,
    # normalized to the proton full-range exactly as the group variant is. For z=1
    # this is identical to the matthia2013 proton read, so both Matthiae models share
    # one absolute normalisation (_calibration_factor).
    if _pe == "perelement":
        return ms.mattia_element_norm_integral(z, phi_MV, emin_mev, emax_mev, n)
    integral_m2_sr = 0.0       # /(m^2 s sr)
    Phi = (z / a) * phi_MV     # effective modulation in MeV/nuc for this species
    T_prev = j_prev = None
    for k in range(n):
        T = emin_mev * (emax_mev / emin_mev) ** (k / (n - 1))   # per-nucleon MeV
        Tm = T + Phi
        factor = (T * (T + 2 * E0_PROTON)) / (Tm * (Tm + 2 * E0_PROTON))
        j = ms.lis_proton(Tm / 1000.0) * factor                # /(m^2 s sr GeV)
        if T_prev is not None:
            dT_gev = (T - T_prev) / 1000.0
            integral_m2_sr += 0.5 * (j + j_prev) * dT_gev
        T_prev, j_prev = T, j
    integral_cm2_sr = integral_m2_sr / 1.0e4                    # -> /(cm^2 s sr)
    # scalar fluence from isotropic upper hemisphere = intensity * 2*pi sr
    return 2.0 * math.pi * integral_cm2_sr                      # /cm^2/s


def _calibration_factor() -> float:
    """Absolute flux calibration under the ACTIVE GCR model (see
    _calibration_factor_for); keyed on the model, so it can never be read on one
    model while the flux integral it scales is on another."""
    return _calibration_factor_for(current_model())


@functools.lru_cache(maxsize=16)
def _calibration_factor_for(model: "GcrModel") -> float:
    """Energy- and species-independent scale that pins the raw LIS integral to the
    canonical solar-minimum GCR proton flux on the lunar surface.

    The bare model overstates the absolute proton flux by ~3.2x (it gives
    ~6.4/cm^2/s 2*pi at phi=400 MV vs the ~2/cm^2/s reference). Because the factor
    is a single multiplicative constant, it rescales every species' absolute flux
    -- and hence absorbed dose and dose-equivalent -- without altering the spectral
    shape, the per-species ratios, or anything in the simulated transport. Pinned at
    GCR_CALIB_PHI_MV so the spectrum still modulates correctly for other phi.

    Under the Matthiae models the raw integral is already the ABSOLUTE Matthiae
    intensity (/cm^2/s/sr; mattia_*_norm_integral returns the proton's own absolute
    integral for z=1 and normalises every heavier species to it), so the factor is
    only the 2*pi sr hemisphere -- the 2.0 pin would discard the model's measured
    normalisation (PAMELA-validated, see GCR_PROTON_FLUX_REF_2PI). Being a constant,
    solar modulation then comes entirely from Matthiae's own W(phi)."""
    if model.perelement in ("matthia2013", "perelement"):
        return UPPER_HEMISPHERE_SR
    with use_model(model):
        return GCR_PROTON_FLUX_REF_2PI / _raw_gcr_integral(1, 1, GCR_CALIB_PHI_MV)


def _gcr_integral(z: int = 1, a: int = 1, phi_MV: float = 400.0,
                  emin_mev: float = 10.0, emax_mev: Optional[float] = None,
                  n: int = 4000) -> float:
    """Calibrated upper-hemisphere scalar fluence rate of ONE GCR species at
    abundance 1.0 (/cm^2/s). Raw LIS integral times the absolute flux calibration."""
    return _calibration_factor() * _raw_gcr_integral(z, a, phi_MV, emin_mev, emax_mev, n)


# ----------------------------------------------------------------------
# LIS spectral form -- per-engine pinning (see make_source.GCR_LIS_VAR)
# ----------------------------------------------------------------------
# make_source evaluates the Usoskin-2005 proton LIS two ways, and the two dose
# engines are validated on DIFFERENT ones -- so each pins its own form rather
# than inheriting the process/env default (which f1348d8 flipped to rigidity):
#   FLOOD  -> "energy"   : the basis OUTER_GAUGE_ANCHOR_CAL and the 0.310 mGy/day
#                          (= 13.2 uGy/h) absorbed anchors were validated on
#                          (baseline 9cb6129); reproduces Chang'E-4 / OLTARIS-Total.
#                          Rigidity reads ~0.48x here (PC 2026-09-16: 0.150 vs 0.302).
#   KERNEL -> "rigidity" : the basis the thin-wall R=D/phi kernel was regenerated
#                          and validated on (f1348d8, gcr-composition-engine-mismatch).
# make_source reads the form once at import (module global GCR_LIS_VAR). Both
# engines now run inside use_model() scopes (below), and the make_source module
# and the absolute calibration are cached PER MODEL, so the flux integral and its
# calibration always come from the same model. Beam-generation subprocesses get
# the model's env explicitly (bridge.generate_source -> current_model().env()), so
# the sampled spectrum and the flux normalisation cannot drift either.
FLOOD_LIS_FORM = "energy"
KERNEL_LIS_FORM = "rigidity"


# ----------------------------------------------------------------------
# GCR model configuration -- one explicit, immutable object
# ----------------------------------------------------------------------
# Four env knobs select the GCR model that make_source (beam) and this module
# (flux normalisation) evaluate. They used to be switched by mutating os.environ
# and dropping lru_caches, which made the model PROCESS-GLOBAL: a thin-wall fold
# (rigidity) rendered in one GUI thread could flip the LIS form under a flood MC
# running in another, and a result carried no record of the model behind it.
# GcrModel names the model as a value; use_model() scopes it to the calling
# thread; every cache is keyed on it; results carry it (and a provenance stamp).
# The env is still read as the DEFAULT model, so CLI/env usage is unchanged.
# Defaults mirror make_source's own (GCR_LIS_VAR / GCR_PERELEMENT /
# GCR_EMAX_PER_NUC / GCR_SHAPE).
_MODEL_ENV = {
    "lis_form":     ("LUNARSIM_GCR_LIS", "rigidity"),
    "perelement":   ("LUNARSIM_GCR_PERELEMENT", "perelement"),
    "emax_per_nuc": ("LUNARSIM_GCR_EMAX_PER_NUC", "20000"),
    "shape":        ("LUNARSIM_GCR_SHAPE", "pernuc"),
}


@dataclass(frozen=True)
class GcrModel:
    """The GCR input model a dose number was produced under. Hashable, so it keys
    the make_source / calibration caches; its env() is what make_source sees."""
    lis_form: str = "rigidity"
    perelement: str = "perelement"
    emax_per_nuc: float = 2.0e4
    shape: str = "pernuc"

    @classmethod
    def from_env(cls, environ=None) -> "GcrModel":
        if environ is None:
            with _MAKE_SOURCE_LOCK:     # never read a half-patched env (_make_source_for)
                vals = {f: os.environ.get(var, default)
                        for f, (var, default) in _MODEL_ENV.items()}
        else:
            vals = {f: environ.get(var, default) for f, (var, default) in _MODEL_ENV.items()}
        vals["emax_per_nuc"] = float(vals["emax_per_nuc"])
        return cls(**vals)

    def env(self) -> dict:
        """The env vars make_source reads, as strings."""
        return {var: (f"{getattr(self, f):g}" if f == "emax_per_nuc"
                      else str(getattr(self, f)))
                for f, (var, _d) in _MODEL_ENV.items()}

    def flood(self) -> "GcrModel":
        """The model the deep FLOOD engine runs under: energy LIS form (its CAL
        basis) and the 5-ion group model mapped by flood_model_for."""
        return dataclasses.replace(self, lis_form=FLOOD_LIS_FORM,
                                   perelement=flood_model_for(self.perelement))

    def label(self) -> str:
        return (f"lis={self.lis_form} model={self.perelement} "
                f"emax={self.emax_per_nuc:g} shape={self.shape}")


# Per-thread model override set by use_model(); falls back to the env.
_model_local = threading.local()
# make_source reads its env at import, so building an instance briefly sets the
# model's env vars; serialise that (and env reads in GcrModel.from_env) so no
# thread interleaves an import or sees the temporarily patched env.
_MAKE_SOURCE_LOCK = threading.RLock()


def current_model() -> GcrModel:
    """The GCR model active on THIS thread: the innermost use_model() scope, else
    the process env (the CLI / service default)."""
    m = getattr(_model_local, "model", None)
    return m if m is not None else GcrModel.from_env()


@contextlib.contextmanager
def use_model(model: GcrModel):
    """Run the block under `model` on the calling thread only. Nothing global is
    mutated, so concurrent engines (a GUI fold beside a running flood) cannot
    leak their model into each other."""
    prev = getattr(_model_local, "model", None)
    _model_local.model = model
    try:
        yield model
    finally:
        _model_local.model = prev


@functools.lru_cache(maxsize=16)
def _make_source_for(model: GcrModel):
    """Import make_source.py with `model`'s env in effect (it reads the env at
    import), then restore the env. One cached instance per model."""
    with _MAKE_SOURCE_LOCK:
        new = model.env()
        saved = {k: os.environ.get(k) for k in new}
        os.environ.update(new)
        try:
            spec = importlib.util.spec_from_file_location("make_source", str(MAKE_SOURCE))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return mod


# Backward-compatible cache handles (tests and older harnesses call these).
_load_make_source.cache_clear = _make_source_for.cache_clear
_calibration_factor.cache_clear = _calibration_factor_for.cache_clear


def _retarget(**changes) -> None:
    """Apply a setter to the active use_model() scope too, so set_lis_form /
    set_perelement_model inside a scope are not silently shadowed by it."""
    m = getattr(_model_local, "model", None)
    if m is not None:
        _model_local.model = dataclasses.replace(m, **changes)


def set_lis_form(form: str) -> None:
    """Set the DEFAULT GCR LIS spectral form (process env; make_source subprocesses
    see it) for code that does not pass a model. The engines no longer rely on
    this: run_composition and fold_gcr_thinwall each scope their own validated form
    with use_model(), so neither can leave the other's form behind."""
    if form not in (FLOOD_LIS_FORM, KERNEL_LIS_FORM):
        raise ValueError(f"unknown LIS form {form!r} "
                         f"(expected {FLOOD_LIS_FORM!r} or {KERNEL_LIS_FORM!r})")
    os.environ["LUNARSIM_GCR_LIS"] = form
    _retarget(lis_form=form)


# ----------------------------------------------------------------------
# Provenance -- which code + model produced a number
# ----------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
# Paths whose edits change a dose: a dirty flag on these means the number came from
# code that differs from the stamped commit.
_PROVENANCE_PATHS = ("lunarsim", "make_source.py", "lunar_environment.txt")

# GCR ring history weighting the flood source is built with -- must match
# make_source.GCR_RING_WEIGHTS's default ("solidangle" since 2026-11-15; legacy
# "equal" before). The bridge passes os.environ to make_source, so the env var
# read here is the one the subprocess sees. Stamped on flood results only (the
# thin-wall kernel uses its own concentric-shell source, kernel_gen/templates).
RING_WEIGHTS_DEFAULT = "solidangle"
RING_WEIGHTS_ENV = "LUNARSIM_GCR_RING_WEIGHTS"


def ring_weights() -> str:
    return os.environ.get(RING_WEIGHTS_ENV, RING_WEIGHTS_DEFAULT)


@functools.lru_cache(maxsize=1)
def _git_state() -> str:
    """Short commit SHA, '+dirty' if any dose-relevant path has uncommitted edits.
    Cached for the process: a service restarted after each pull (runbook) stamps
    the code it is actually running."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=5,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no",
                                "--", *_PROVENANCE_PATHS], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=5,
                               check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _file_digest(path: Path) -> str:
    """First 10 hex chars of a data file's SHA-256 -- identifies the exact kernel."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:10]
    except OSError:
        return "missing"


def sky_open_fraction(horizon_deg: float = 0.0) -> float:
    """Open fraction of the 2pi sky under a uniform horizon mask at elevation
    alpha: Omega_open / 2pi = 1 - sin(alpha). Must equal
    make_source.open_sky_fraction (tested)."""
    a = float(horizon_deg or 0.0)
    if not 0.0 <= a < 90.0:
        raise ValueError(f"horizon elevation must be in [0, 90) deg, got {a!r}")
    return 1.0 - math.sin(math.radians(a))


def orbit_sky_factor(moon_block: float = 0.0) -> float:
    """Open sky of a free-flying orbit relative to the surface's open 2pi plain:
    2(1 - f), f = fraction of 4pi the Moon blocks (orbit-averaged). Must equal
    make_source.full_sky_factor (tested). NRHO f ~ 0.0015 -> 1.997."""
    f = float(moon_block or 0.0)
    if not 0.0 <= f < 0.5:
        raise ValueError(f"moon_block must be in [0, 0.5), got {f!r}")
    return 2.0 * (1.0 - f)


def _sky_open(result) -> float:
    """Sky factor for a flood RunResult. The masked source keeps the same total
    histories on the open sky only, and the outer gauge counts every launched
    primary, so the per-gauge-fluence dose is a per-OPEN-sky-primary estimate:
    the real rate is that times f_open (primaries per steradian held at the
    open-plain value). Exactly 1.0 for an unmasked surface run.

    Orbit (tier.orbit): the full-sphere source spreads the same histories over
    4pi(1-f); the closed OuterShell gauge reads the same fluence per primary as
    the hemisphere gauge did (its chord set is inversion-symmetric), so the
    per-primary dose times 2(1-f) holds the per-steradian GCR intensity at the
    surface value. CAL (1.0 since 2026-12-19; geometric) is the same in orbit.
    The pooled PC check (2026-12-18, at CAL 0.949) put the orbit flood at ~0.91x
    the no-floor kernel x 2(1-f), flat with depth, i.e. ~0.96x at CAL 1.0."""
    tier = getattr(result, "tier", None)
    if getattr(tier, "orbit", False):
        return orbit_sky_factor(getattr(tier, "moon_block", 0.0))
    h = getattr(tier, "horizon_deg", 0.0) or 0.0
    return sky_open_fraction(h) if h else 1.0


def spe_horizon_factor(scenario, spec) -> tuple:
    """(factor, mode) the SPE fold multiplies its sky fraction by for a site horizon.

    The depth kernel is a spherical shell, so a dome (slant = areal density at every
    elevation) loses exactly the masked solid angle: an isotropic event is scaled by
    f_open = 1 - sin(alpha), as the GCR flood A/B confirmed for domes (2026-12-03).
    Any other shape keeps factor 1: its low-elevation rays cross more material and
    carry less of the dose than the shell model assumes (buried150 GCR skin kept 0.77
    at 20 deg vs f_open 0.66), so crediting f_open would understate the dose. Not
    crediting the horizon there is conservative and is flagged. A beamed event
    (sky 1.0) arrives from the Sun, which every scenario places at 45 deg elevation,
    above any preset horizon. The beamed upper bound is left unmasked, and a Sun
    below the horizon is also left unmasked, which is conservative.
    Returns mode "open" | "masked" | "not credited (shape)" | "beamed (Sun above
    horizon)" | "beamed (Sun below horizon, not masked)"."""
    a = float(getattr(scenario, "horizon_deg", 0.0) or 0.0)
    if not a:
        return 1.0, "open"
    f = sky_open_fraction(a)
    if float(getattr(scenario, "sky_fraction", SPE_SKY_ISOTROPIC)) >= SPE_SKY_BEAMED:
        sun_elev = 90.0 - float(getattr(scenario, "zenith_deg", 45.0))
        return 1.0, ("beamed (Sun above horizon)" if sun_elev >= a
                     else "beamed (Sun below horizon, not masked)")
    if getattr(spec, "shape", None) == "dome":
        return f, "masked"
    return 1.0, "not credited (shape)"


def spe_orbit_scenario(scenario, moon_block: float = 0.0):
    """The SPE scenario for a free-flying module: an isotropic event arrives from
    the whole sky the Moon leaves open, so the fluence share is 1 - f (twice the
    surface's 0.5 at NRHO). The depth kernel is a spherical shell, so it needs no
    other change; the beamed bound (1.0) is then practically the same number.
    Horizon cleared: there is no ground. Use f = 0 for design: an event is not
    orbit-averaged, and one arriving near apolune sees essentially the whole sky
    (f = 0 is at most ~8% high, if it struck at perilune)."""
    f = float(moon_block or 0.0)
    orbit_sky_factor(f)                                   # validates 0 <= f < 0.5
    return dataclasses.replace(scenario, sky_fraction=1.0 - f, horizon_deg=0.0,
                               orbit=True)


def horizon_stamp(tier) -> dict:
    """Provenance extra for a masked or orbit run; empty for the open plain (old
    rows, which carry no horizon= / orbit= key, are therefore read as surface)."""
    if getattr(tier, "orbit", False):
        return {"orbit": True,
                "moon_block": float(getattr(tier, "moon_block", 0.0) or 0.0)}
    h = getattr(tier, "horizon_deg", 0.0) or 0.0
    return {"horizon_deg": float(h)} if h else {}


def provenance(model: Optional[GcrModel] = None, engine: str = "",
               **extra) -> dict:
    """Stamp for a result: code version, GCR model, CAL, engine, UTC date. Pure
    bookkeeping -- nothing here feeds the physics."""
    model = model or current_model()
    stamp = {"git": _git_state(), "engine": engine,
             **dataclasses.asdict(model),
             **({"rings": ring_weights()} if engine == "flood" else {}),
             "cal": OUTER_GAUGE_ANCHOR_CAL,
             "date": datetime.datetime.now(datetime.timezone.utc).strftime(
                 "%Y-%m-%dT%H:%MZ")}
    stamp.update(extra)
    return stamp


def provenance_str(stamp: Optional[dict]) -> str:
    """One-line key=value form of a provenance stamp (for CSVs and reports)."""
    if not stamp:
        return ""
    return " ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in stamp.items() if v != "")


def parse_provenance(text: str) -> dict:
    """Inverse of provenance_str (values stay strings)."""
    return dict(tok.split("=", 1) for tok in (text or "").split() if "=" in tok)


def provenance_mismatch(text: str, model: GcrModel, cal: Optional[float] = None) -> list:
    """Reasons a stamped row was NOT produced under `model` (and CAL): empty if it
    matches. An unstamped row returns ['unstamped'] -- its model is unknown."""
    got = parse_provenance(text)
    if not got:
        return ["unstamped"]
    want = {k: (f"{v:g}" if isinstance(v, float) else str(v))
            for k, v in dataclasses.asdict(model).items()}
    want["cal"] = f"{OUTER_GAUGE_ANCHOR_CAL if cal is None else cal:g}"
    if got.get("engine") == "flood":
        # rows stamped before 2026-11-15 carry no rings= key: they ran "equal"
        got = {"rings": "equal", **got}
        want["rings"] = ring_weights()
    return [f"{k}={got.get(k, '?')} (expected {v})"
            for k, v in want.items() if got.get(k) != v]


# ----------------------------------------------------------------------
# Per-element GCR LIS model -- default 'perelement' (see make_source.GCR_PERELEMENT)
# ----------------------------------------------------------------------
# The shipped baseline represents every non-proton species with the proton LIS
# shape scaled per nucleon and modulated by Phi=(Z/A)*phi (the "proton-clone"
# ansatz). That over-weights heavy ions at the input and inflates the thin-wall
# <Q> (zero-shield water point reads ~11 vs the arXiv-2511.09040 arbiter ~5.6).
# "matthia2013" replaces the shape AND abundance of each representative ion with
# its group's Matthiae-2013 (DLR modified-ISO) analytic per-element LIS, with the
# single modulation parameter W self-calibrated to phi by matching the Matthiae
# proton SHAPE to the tool's own force-field proton spectrum (flux<->flux, no dose
# target -- target-blind). Validated on the laptop (paper/mattia2013_lis_fold.py):
# <Q>(0)=6.19, He/H dose 0.443, H/He/Z>=3 split 41.3/18.3/40.4 %.
#
# Like the LIS form, the model is a GcrModel field: caches are keyed on it and
# beam subprocesses receive its env explicitly, so the sampled beam spectrum and
# the flux normalization cannot drift apart.
# Default "perelement" (since 2026-10-28; was "none"): the CLI now runs the same
# validated Matthiae model the GUI service sets. "none" stays selectable as the
# explicit legacy option. Must match make_source.GCR_PERELEMENT's default.
PERELEMENT_MODEL = os.environ.get("LUNARSIM_GCR_PERELEMENT", "perelement")
# "perelement": each GCR species is a single element carried individually (the
# 10-ion set H/He/C/N/O/Ne/Mg/Si/Ca/Fe), with its own single-element Matthiae
# spectrum AND its own Geant4 fragmentation. Unlike "matthia2013" this is NOT a
# re-fold of the 5-ion kernel -- it needs a dedicated per-element kernel regen
# (gcr_thinwall_kernel_perelem.json) because fragmentation differs per ion. The
# proton (z=1) read is identical to matthia2013, so _calibration_factor is
# unchanged across both Matthiae models.
PERELEMENT_MODELS = ("none", "matthia2013", "perelement")


def set_perelement_model(model: str) -> None:
    """Set the DEFAULT per-element GCR LIS model (process env; make_source
    subprocesses see it) for code that does not pass a model. The engines scope
    their own model with use_model() instead (see GcrModel)."""
    if model not in PERELEMENT_MODELS:
        raise ValueError(f"unknown per-element model {model!r} "
                         f"(expected one of {PERELEMENT_MODELS})")
    os.environ["LUNARSIM_GCR_PERELEMENT"] = model
    _retarget(perelement=model)


def flood_model_for(model: str) -> str:
    """Map an active per-element model to the model the FLOOD (deep, >~19 g/cm^2)
    engine must run under. The flood transports the 5 representative ions
    (H/He/C/Si/Fe), so the 10-single-element 'perelement' composition cannot drive
    it directly; it maps to 'matthia2013', the coherent 5-ion Matthiae model (group
    abundances AND spectra from the same 28-element LIS, absolute normalisation).
    The flood thus reads the same Matthiae GCR field as the per-element thin kernel.

    History: until 2026-10-27 'perelement' collapsed to 'none', so the flood ran the
    hand-set GCR_COMPOSITION (C/Si/Fe 4.7-7.1x Matthiae) on the soft proton clone
    pinned to 2.0/cm^2/s -- a compensating pair that matched OLTARIS for the wrong
    reason (memory [[flood-heavy-abundance-overweight]]). 'none' is kept as the
    explicit legacy option and stays 'none'; 'matthia2013' stays 'matthia2013'."""
    return "matthia2013" if model == "perelement" else model


@contextlib.contextmanager
def flood_baseline_model():
    """Pin the per-element GCR model to its flood value (see flood_model_for) for
    the duration of a flood evaluation, then restore the caller's model. A no-op
    unless the active model is 'perelement', so matthia2013/none callers pay no
    cache-clear. This is what keeps the global LUNARSIM_GCR_PERELEMENT=perelement
    env -- which fold_gcr_thinwall sets to drive the 10-ion thin kernel -- from
    feeding single-element spectra to the 5-ion flood: the flood runs the coherent
    matthia2013 group model for both its normalization and make_source beam.
    Scoped to the calling thread via use_model(); the process env is untouched."""
    current = current_model()
    target = flood_model_for(current.perelement)
    if target == current.perelement:
        yield
        return
    with use_model(dataclasses.replace(current, perelement=target)):
        yield


def matthia_composition(phi_MV: float = 400.0):
    """Return the 5-representative-ion GCR composition with Matthiae-2013 group
    abundances (relative to H=1) at the given modulation, in the same 6-tuple
    layout as GCR_COMPOSITION. Species identities, A, and groupings are unchanged
    from the shipped baseline -- only the abundances come from the integrated
    Matthiae per-element LIS instead of the representative order-of-magnitude
    values. Used when PERELEMENT_MODEL == 'matthia2013'."""
    ms = _load_make_source()
    comp = []
    for name, particle, z, a, _ab, group in GCR_COMPOSITION:
        ab = ms.mattia_group_abundance(z, phi_MV)
        comp.append((name, particle, z, a, ab, group))
    return comp


def active_composition(phi_MV: float = 400.0):
    """The GCR composition the active per-element model dictates: the shipped
    GCR_COMPOSITION under 'none', or the Matthiae-abundance variant under
    'matthia2013'. Reads the active model (what make_source subprocesses will see)."""
    if current_model().perelement == "matthia2013":
        return matthia_composition(phi_MV)
    return GCR_COMPOSITION


def gcr_scalar_fluence_rate(phi_MV: float = 400.0,
                            emin_mev: float = 10.0, emax_mev: Optional[float] = None,
                            n: int = 4000) -> float:
    """Upper-hemisphere scalar fluence rate of GCR protons at the lunar surface
    (protons /cm^2/s). Thin wrapper over _gcr_integral for Z=A=1."""
    return _gcr_integral(1, 1, phi_MV, emin_mev, emax_mev, n)


def gcr_species_fluence_rate(z: int, a: int, abundance: float,
                             phi_MV: float = 400.0) -> float:
    """Real scalar fluence rate (/cm^2/s) of a GCR ion of charge Z, mass A and
    number abundance (relative to H), at the lunar surface."""
    return abundance * _gcr_integral(z, a, phi_MV)


# ----------------------------------------------------------------------
# Assessment
# ----------------------------------------------------------------------
@dataclass
class DoseAssessment:
    real_flux_cm2_s: float          # GCR scalar fluence rate used to normalise
    sim_fluence_cm2: float          # OuterShell scalar fluence (sim)
    dose_rate_gy_s: float           # absorbed dose rate at crew position
    quality_factor: float
    mission_days: float
    rel_err: Optional[float] = None         # statistical rel. error of the dose rate
    # statistical rel. error of the DOSE-EQUIVALENT rate, from the dose-eq tallies'
    # own batch scatter (composition path). rel_err above is the ABSORBED error and
    # misses the quality-factor scatter of rare high-LET tracks; None if unknown.
    eq_rel_err: Optional[float] = None
    contributions: Optional[list] = None    # per-species dose-rate breakdown (composition)
    neutron_fraction: Optional[float] = None  # fraction of H carried by wall-bred secondary neutrons
    # LND-style entry-channel split of the SKIN absorbed dose (EntryChannelDose
    # scorer): share deposited by lineages that entered the lining neutral / as a
    # neutron. Charged share = 1 - neutral_dose_fraction. None for older runs and
    # for the kernel path.
    neutral_dose_fraction: Optional[float] = None
    neutron_abs_fraction: Optional[float] = None
    # Harness-only thin Si detector on the same wall face (LUNARSIM_SI_DETECTOR_UM):
    # D_Si / D_skin and its charged-entry part, so dose-to-silicon = skin absorbed
    # rate x ratio, comparable with Si instruments with no conversion factor.
    si_to_skin_ratio: Optional[float] = None
    si_charged_to_skin_ratio: Optional[float] = None
    si_charged_rel_err: Optional[float] = None  # the Si charged dose's own statistical rel. error
    # the Si neutral-entry part (LND C1 "neutral") and its neutron / gamma split
    si_neutral_to_skin_ratio: Optional[float] = None
    si_neutron_to_skin_ratio: Optional[float] = None
    si_gamma_to_skin_ratio: Optional[float] = None
    si_neutral_rel_err: Optional[float] = None
    # charged-entry Si dose-equivalent (ICRP-60 Q of the WATER LET, per step) and the
    # charged Si dose split into geometry.SI_LET_EDGES_KEV_UM water-LET bins, both
    # relative to skin dose: <Q>_charged = H / D_charged, LET spectrum = bins / sum
    si_doseeq_charged_to_skin_ratio: Optional[float] = None
    si_doseeq_charged_rel_err: Optional[float] = None
    si_charged_let_ratios: Optional[tuple] = None
    regime: Optional[str] = None           # None=flood MC path; "thinwall"=phantom-matched kernel fold
    # code version + GCR model + CAL behind this number (see provenance()); None for
    # single-species assess() results
    provenance: Optional[dict] = None
    # Relative uncertainty of the dose-equivalent from the solar-modulation
    # potential's own reconstruction error (PHI_SIGMA_MV, 1 sigma), and how it was
    # obtained ("kernel refold" exact / "sweep slope" approximate). Counted in the
    # headline +/- with the MC error (headline_rel_err). None = not evaluated.
    phi_rel_err: Optional[float] = None
    phi_err_method: Optional[str] = None

    # ---- absorbed dose ----
    @property
    def dose_rate_ugy_day(self) -> float:
        return self.dose_rate_gy_s * SECONDS_PER_DAY * 1.0e6      # uGy/day

    @property
    def annual_mgy(self) -> float:
        return self.dose_rate_gy_s * SECONDS_PER_DAY * DAYS_PER_YEAR * 1.0e3

    # ---- dose equivalent H = Q*D (an effective dose only for an organ-weighted fold) ----
    @property
    def equiv_rate_msv_day(self) -> float:
        return self.dose_rate_gy_s * SECONDS_PER_DAY * self.quality_factor * 1.0e3

    @property
    def mission_msv(self) -> float:
        return self.equiv_rate_msv_day * self.mission_days

    @property
    def annual_msv(self) -> float:
        return self.equiv_rate_msv_day * DAYS_PER_YEAR

    # ---- safety verdict ----
    def fraction_of(self, limit_key: str = "career") -> float:
        return self.mission_msv / DOSE_LIMITS_MSV[limit_key]

    def verdict(self, limit_key: str = "career") -> str:
        f = self.fraction_of(limit_key)
        if f < 0.5:
            return "SAFE"
        if f < 1.0:
            return "MARGINAL"
        return "EXCEEDS LIMIT"

    def summary(self, limit_key: str = "career") -> dict:
        return {
            "dose_rate_uGy_per_day": round(self.dose_rate_ugy_day, 3),
            "annual_mGy": round(self.annual_mgy, 2),
            "equivalent_mSv_per_day": round(self.equiv_rate_msv_day, 4),
            "mission_mSv": round(self.mission_msv, 1),
            "mission_days": self.mission_days,
            "quality_factor": self.quality_factor,
            "limit_mSv": DOSE_LIMITS_MSV[limit_key],
            "fraction_of_limit": round(self.fraction_of(limit_key), 3),
            "verdict": self.verdict(limit_key),
        }


# ICRP-60 -> NASA/Cucinotta Q at the ORGAN level (Option C i3, measured 1.20).
# Only used where no NASA-Q twin was scored (the thin-wall kernel fold bakes
# ICRP-60 Q into its organ shells). A convention ratio, never a fit.
NASA_Q_ORGAN_RATIO = 1.20


def career_basis(a_icrp: Optional["DoseAssessment"],
                 a_nasa: Optional["DoseAssessment"] = None):
    """(assessment, label) the NASA CAREER limit is judged on.

    NASA-STD-3001's 600 mSv career limit is an effective dose evaluated with the
    NASA/Cucinotta quality factor, so judging an ICRP-60 Q(L) number against it
    reads ~15-20% optimistic (review 2026-12-08 #7). The verdict therefore uses:
      * the scored NASA-Q twin (same transport, only Q differs) when present;
      * else the ICRP assessment with Q x NASA_Q_ORGAN_RATIO (organ-level, kernel).
    The ICRP number stays the displayed headline (and the ESA basis);
    this only changes which number the NASA limit row divides. Post-hoc policy
    comparison -- nothing feeds back into transport or the fold (target-blind)."""
    if a_nasa is not None:
        return a_nasa, "NASA-Q (scored twin)"
    if a_icrp is None:
        return None, None
    return (dataclasses.replace(a_icrp,
                                quality_factor=a_icrp.quality_factor * NASA_Q_ORGAN_RATIO),
            f"NASA-Q est. (ICRP-60 × {NASA_Q_ORGAN_RATIO:.2f}, organ level)")


def _doseeq_attr(skin: bool, qf: str) -> str:
    """Name of the RunResult/ConvergedResult dose-equivalent attribute for the
    chosen scorer target (skin lining vs central phantom) and quality-factor model.
    qf="icrp" -> ICRP-60 Q(L) scorer; qf="nasa" -> NASA/Cucinotta Q twin. Both are
    scored on the SAME transport, so switching qf only re-reads a different Sv
    column -- the emergent Q is computed per design, never scaled."""
    if qf not in ("icrp", "nasa"):
        raise ValueError(f"qf must be 'icrp' or 'nasa', got {qf!r}")
    suffix = "_nasa_sv" if qf == "nasa" else "_sv"
    return ("skin_doseeq" if skin else "phantom_doseeq") + suffix


def assess(result: RunResult,
           mission_days: float = 365.0,
           quality_factor: float = DEFAULT_QUALITY_FACTOR,
           phi_MV: Optional[float] = None,
           skin: bool = False,
           qf: str = "icrp") -> Optional[DoseAssessment]:
    """Convert a completed RunResult into a physical DoseAssessment.

    skin=False (default) normalises the central crew phantom point dose; skin=True
    normalises the inner-wall lining shell -- a habitat-wide dose with far better
    statistics (it differs from the phantom mainly by having no self-shielding, so
    it tends to read a bit higher). Both go through the identical fluence
    normalisation.

    Returns None if the run lacks the dose / outer-fluence needed to normalise.
    phi_MV defaults to the run's own source modulation (worst-case solar min)."""
    dose_gy = result.skin_dose_gy if skin else result.dose_gy
    if dose_gy is None or not result.fluence_outside:
        return None
    if phi_MV is None:
        phi_MV = result.tier.phi_mv

    real_flux = gcr_scalar_fluence_rate(phi_MV)
    sim_fluence_cm2 = result.fluence_outside * 100.0          # /mm^2 -> /cm^2
    gc = _gauge_corr(result.spec) * _sky_open(result)        # horizon mask: f_open
    dose_rate_gy_s = dose_gy * real_flux / sim_fluence_cm2 * OUTER_GAUGE_ANCHOR_CAL * gc

    # Prefer the emergent ICRP-60 Q(L) from the matching LET-weighted scorer (H/D)
    # over the flat default. Both targets now carry their own dose-eq scorer, so
    # the central phantom's (harder, HZE-stopping) field gets its own Q instead of
    # the flat field value.
    eff_q = quality_factor
    doseeq_sv = getattr(result, _doseeq_attr(skin, qf), None)
    if doseeq_sv is not None and dose_gy:
        eff_q = doseeq_sv / dose_gy

    return DoseAssessment(
        real_flux_cm2_s=real_flux,
        sim_fluence_cm2=sim_fluence_cm2,
        dose_rate_gy_s=dose_rate_gy_s,
        quality_factor=eff_q,
        mission_days=mission_days,
        neutron_fraction=getattr(result, "neutron_doseeq_fraction", None),
        neutral_dose_fraction=getattr(result, "neutral_dose_fraction", None),
        neutron_abs_fraction=getattr(result, "neutron_abs_fraction", None),
        si_to_skin_ratio=getattr(result, "si_to_skin_ratio", None),
        si_charged_to_skin_ratio=getattr(result, "si_charged_to_skin_ratio", None),
        si_charged_rel_err=getattr(result, "si_charged_rel_err", None),
        si_neutral_to_skin_ratio=getattr(result, "si_neutral_to_skin_ratio", None),
        si_neutron_to_skin_ratio=getattr(result, "si_neutron_to_skin_ratio", None),
        si_gamma_to_skin_ratio=getattr(result, "si_gamma_to_skin_ratio", None),
        si_neutral_rel_err=getattr(result, "si_neutral_rel_err", None),
        si_doseeq_charged_to_skin_ratio=getattr(result, "si_doseeq_charged_to_skin_ratio", None),
        si_doseeq_charged_rel_err=getattr(result, "si_doseeq_charged_rel_err", None),
        si_charged_let_ratios=getattr(result, "si_charged_let_ratios", None),
    )


def assess_composition(species_results: list,
                       mission_days: float = 365.0,
                       quality_factor: float = DEFAULT_QUALITY_FACTOR,
                       phi_MV: float = 400.0,
                       skin: bool = False,
                       qf: str = "icrp",
                       model: Optional[GcrModel] = None) -> Optional[DoseAssessment]:
    """Sum the per-species crew dose over a GCR composition.

    model is the GCR model the flux normalisation is evaluated under. It should be
    the model the MC beam was generated under (jobs.ConvergedComposition.model);
    the default is the flood model of the active configuration
    (current_model().flood(): energy LIS form + 5-ion group model), i.e. what
    jobs.run_composition runs by default.

    species_results is a list of (species_tuple, result) pairs, where
    species_tuple == (name, particle, Z, A, abundance, group) (a GCR_COMPOSITION
    row) and result is that species' completed run (RunResult / ConvergedResult).

    Each species is normalised by its OWN real flux exactly as assess() does for
    protons -- dose_rate_i = D_i * Phi_i / F_i -- then the rates are summed. The
    quality factor maps the summed absorbed dose to dose-equivalent: when the
    matching LET-weighted dose-equivalent scorer is present (both the skin lining
    AND the central phantom now carry one), the per-species dose-equivalent is
    normalised exactly like the absorbed dose and the EFFECTIVE field Q emerges as
    (sum H / sum D) -- so HZE ions are weighted by their real high-LET quality, not
    a flat field value. Falls back to the supplied flat quality_factor only for
    older runs with no dose-eq CSV. Returns None if no species yielded a usable dose."""
    total_rate = 0.0
    total_eqrate = 0.0       # LET-weighted dose-equivalent rate (Sv/s)
    total_neu_eqrate = 0.0   # neutron-lineage part of that dose-equivalent rate
    neu_eqrate_denom = 0.0   # dose-eq rate summed only over species that reported a fraction
    # entry-channel split: per-species skin fractions weighted by that species'
    # SKIN absorbed rate (the basis the fraction was measured on, whichever
    # target `skin` selects for the headline)
    # (the thin-Si ratios are also relative to skin dose, so they weight the same way)
    split_num = {"neutral_dose_fraction": 0.0, "neutron_abs_fraction": 0.0,
                 "si_to_skin_ratio": 0.0, "si_charged_to_skin_ratio": 0.0,
                 "si_neutral_to_skin_ratio": 0.0, "si_neutron_to_skin_ratio": 0.0,
                 "si_gamma_to_skin_ratio": 0.0, "si_doseeq_charged_to_skin_ratio": 0.0}
    split_den = dict.fromkeys(split_num, 0.0)
    # the LET-binned charged Si ratios, weighted bin-wise the same way; dropped
    # (None) unless every species that reached the skin carries a full spectrum
    let_num = None
    let_den = 0.0
    let_complete = True
    # Si channel rates and their variances, summed like `var`; a channel's error is
    # unknown (None) once any species lacks it
    si_chan = ("charged", "neutral", "doseeq_charged")
    si_rate = dict.fromkeys(si_chan, 0.0)
    si_var = dict.fromkeys(si_chan, 0.0)
    have_si_relerr = dict.fromkeys(si_chan, True)
    total_flux = 0.0
    var = 0.0                # sum of (rate_i * relerr_i)^2  for combined error
    eq_var = 0.0             # the same for the dose-equivalent rate
    have_eq_relerr = True    # every species carries a dose-eq batch error
    have_doseeq = True       # both targets carry a dose-eq scorer; cleared if any species lacks it
    have_relerr = True       # every species has >=2 batches; cleared if any lacks an error
    contributions = []
    sim_fluence_used = 0.0
    # The flood transports 5 representative ions, so its per-species flux
    # normalization (gcr_species_fluence_rate -> _gcr_integral) must read the 5-ion
    # matthia2013 group model on the energy form -- never single-element spectra
    # under band-representative abundances, nor the kernel's rigidity form. Scope
    # the model to this thread for the duration (nothing global is touched).
    model = model or current_model().flood()
    with use_model(model):
      for sp, result in species_results:
        name, particle, z, a, abundance, group = sp
        dose_gy = result.skin_dose_gy if skin else result.dose_gy
        if dose_gy is None or not result.fluence_outside:
            continue
        flux_i = gcr_species_fluence_rate(z, a, abundance, phi_MV)
        sim_fluence_cm2 = result.fluence_outside * 100.0      # /mm^2 -> /cm^2
        gc = _gauge_corr(result.spec) * _sky_open(result)    # horizon mask: f_open
        rate_i = dose_gy * flux_i / sim_fluence_cm2 * OUTER_GAUGE_ANCHOR_CAL * gc
        relerr_raw = (result.skin_dose_rel_err if skin else result.dose_rel_err)
        # A species with <2 batches has no error estimate. That is UNKNOWN, not
        # zero: folding it in as 0.0 would let it pose as a perfectly-converged
        # zero-variance term and understate the combined error (see rel_err below).
        have_relerr = have_relerr and relerr_raw is not None
        relerr_i = relerr_raw or 0.0
        total_rate += rate_i
        total_flux += flux_i
        var += (rate_i * relerr_i) ** 2
        sim_fluence_used = sim_fluence_cm2                    # representative (protons)
        # LET-weighted dose-equivalent rate from the matching scorer (ICRP-60 Q(L)
        # or the NASA/Cucinotta Q twin, per `qf`).
        doseeq_sv = getattr(result, _doseeq_attr(skin, qf), None)
        eqrate_i = q_i = None
        if doseeq_sv is not None:
            eqrate_i = doseeq_sv * flux_i / sim_fluence_cm2 * OUTER_GAUGE_ANCHOR_CAL * gc
            total_eqrate += eqrate_i
            eq_rel_i = getattr(result, _doseeq_attr(skin, qf)[:-3] + "_rel_err", None)
            have_eq_relerr = have_eq_relerr and eq_rel_i is not None
            eq_var += (eqrate_i * (eq_rel_i or 0.0)) ** 2
            q_i = eqrate_i / rate_i if rate_i else None
            # dose-weight this species' neutron fraction by its dose-eq contribution
            # (a heavy ion at 20% neutron fraction weighs by how much H it carries)
            f_i = getattr(result, "neutron_doseeq_fraction", None)
            if f_i is not None:
                total_neu_eqrate += f_i * eqrate_i
                neu_eqrate_denom += eqrate_i
        else:
            have_doseeq = False                              # a species is missing it
        if result.skin_dose_gy:
            skin_rate_i = (result.skin_dose_gy * flux_i / sim_fluence_cm2
                           * OUTER_GAUGE_ANCHOR_CAL * gc)
            for key in split_num:
                frac_i = getattr(result, key, None)
                if frac_i is not None:
                    split_num[key] += frac_i * skin_rate_i
                    split_den[key] += skin_rate_i
            let_i = getattr(result, "si_charged_let_ratios", None)
            if let_i is None or (let_num is not None and len(let_i) != len(let_num)):
                let_complete = False
            else:
                let_num = [(let_num[k] if let_num else 0.0) + r * skin_rate_i
                           for k, r in enumerate(let_i)]
                let_den += skin_rate_i
            for ch in si_chan:
                ratio_i = getattr(result, f"si_{ch}_to_skin_ratio", None)
                if ratio_i is not None:
                    relerr_si = getattr(result, f"si_{ch}_rel_err", None)
                    have_si_relerr[ch] = have_si_relerr[ch] and relerr_si is not None
                    si_rate[ch] += ratio_i * skin_rate_i
                    si_var[ch] += (ratio_i * skin_rate_i * (relerr_si or 0.0)) ** 2
        contributions.append({
            "species": name, "particle": particle, "group": group,
            "flux_cm2_s": flux_i, "dose_rate_gy_s": rate_i,
            "doseeq_rate_sv_s": eqrate_i, "quality_factor": q_i,
            "rel_err": relerr_i,
        })
    if not contributions:
        return None
    # fraction of the absorbed dose carried by each species (for display)
    for c in contributions:
        c["dose_fraction"] = c["dose_rate_gy_s"] / total_rate if total_rate else 0.0
    # None -- not 0.0 -- while any species still lacks an error estimate, so a
    # convergence loop watching this value reads "unknown" and keeps going rather
    # than stopping on an apparently perfect result built from no statistics.
    rel_err = (var ** 0.5 / total_rate) if (have_relerr and total_rate) else None
    # Effective field Q emerges from the LET-weighted scorer (sum H / sum D);
    # fall back to the flat default when the dose-eq data is unavailable.
    eff_q = (total_eqrate / total_rate
             if have_doseeq and total_eqrate > 0 and total_rate else quality_factor)
    # Combined secondary-neutron dose fraction: dose-equivalent-weighted mean of the
    # per-species fractions (numerator and denominator summed over the same species,
    # so a species missing the scorer simply drops out of both).
    neutron_fraction = (total_neu_eqrate / neu_eqrate_denom
                        if neu_eqrate_denom > 0 else None)
    return DoseAssessment(
        real_flux_cm2_s=total_flux,
        sim_fluence_cm2=sim_fluence_used,
        dose_rate_gy_s=total_rate,
        quality_factor=eff_q,
        mission_days=mission_days,
        rel_err=rel_err,
        eq_rel_err=(eq_var ** 0.5 / total_eqrate
                    if have_doseeq and have_eq_relerr and total_eqrate > 0 else None),
        contributions=contributions,
        neutron_fraction=neutron_fraction,
        **{k: (split_num[k] / split_den[k] if split_den[k] > 0 else None)
           for k in split_num},
        # unknown (None), not zero, while any species lacks a Si error -- as rel_err
        **{f"si_{ch}_rel_err": (si_var[ch] ** 0.5 / si_rate[ch]
                                if have_si_relerr[ch] and si_rate[ch] > 0 else None)
           for ch in si_chan},
        si_charged_let_ratios=(tuple(v / let_den for v in let_num)
                               if let_complete and let_num and let_den > 0 else None),
        phi_rel_err=phi_rel_err_flood(phi_MV),
        phi_err_method="sweep slope",
        provenance=provenance(model, engine="flood",
                              **(horizon_stamp(getattr(species_results[0][1], "tier", None))
                                 if species_results else {})),
    )


# ----------------------------------------------------------------------
# Thin-wall phantom-matched GCR fold  (direct-transmission regime)
# ----------------------------------------------------------------------
# The flood-MC normalisation (OUTER_GAUGE_ANCHOR_CAL * _gauge_corr) bathes the crew
# in a BROAD wall-bred secondary shower -- correct behind thick shielding but a
# spatial "blackout" for a THIN wall, where the crew dose is instead the direct
# transmission of the primary column overhead (a 7.5 mm Al dome read an unphysical
# 3531 mSv/yr under the flood path). Task #17 mapped the crossover: BELOW ~19 g/cm^2
# areal density the phantom-matched narrow beam aimed at the crew is the valid regime;
# above it the broad shower dominates and the two paths meet at ~130 mSv/yr. This
# kernel serves the thin regime by folding a precomputed response R(E)=D_organ/Phi_ff
# (built by dense monoenergetic phantom-matched transport at three ALUMINIUM areal
# densities, per species per organ-shell) against the TRUE free-field GCR flux. It uses
# NO gauge cal and NO 1/R^2 correction -- the only scale is the legitimate free-field
# flux anchor (_calibration_factor), identical to the GCR flux the flood path already
# trusts. Folded per anchor then interpolated in areal density; no per-design MC. Only
# absorbed (D) and ICRP-60 (I) are carried, so the thin-wall headline is ICRP-60
# effective dose. See data/gcr_thinwall_kernel.json and memory
# [[variance-reduction-kernel]] / [[thin-shield-bragg-limit]].
# Per-calibration-material thin-wall kernels. The aluminium kernel is the committed
# reference; other materials (the EVA laminate) ship their own kernel built by the
# same offline harness (lunarsim.kernel_gen) and validated against the Al one in the
# thin-wall regime. A material whose kernel file is not present falls back to the
# aluminium kernel and is flagged indicative (see _gcr_thinwall_calibrated), so the
# tool runs correctly whether or not the EVA kernel has been shipped yet.
_GCR_THINWALL_KERNELS = {
    "aluminium":    Path(__file__).with_name("data") / "gcr_thinwall_kernel.json",
    "evasuit":      Path(__file__).with_name("data") / "gcr_thinwall_kernel_eva.json",
    "polyethylene": Path(__file__).with_name("data") / "gcr_thinwall_kernel_poly.json",
}

# The per-element kernel is MODEL-keyed, not material-keyed: a single 10-ion
# aluminium regen that replaces the 5 Z^2-lumped reps with individually carried
# elements (H/He/C/N/O/Ne/Mg/Si/Ca/Fe), each with its own Matthiae spectrum AND
# its own Geant4 fragmentation. It is loaded only when LUNARSIM_GCR_PERELEMENT
# == "perelement" AND the file is present; otherwise the material kernels above
# stand. Abundances are baked into the JSON (Voronoi per-element sums over
# Z=1-28), so the fold reads sp["abundance"] directly -- no group ab_override.
_GCR_THINWALL_KERNEL_PERELEM = (
    Path(__file__).with_name("data") / "gcr_thinwall_kernel_perelem.json")


def _has_perelem_kernel() -> bool:
    return _GCR_THINWALL_KERNEL_PERELEM.exists()


@functools.lru_cache(maxsize=None)
def _load_gcr_thinwall_kernel_perelem() -> dict:
    with open(_GCR_THINWALL_KERNEL_PERELEM) as fh:
        return json.load(fh)


# Per-element kernels transported through a NON-aluminium wall (same 10 ions, base +
# 20 GeV/n tail nodes, shell wall, production skin; built by
# paper/kernel_material_perelem.py, bare anchor shared with the Al kernel). Under the
# per-element model a polyethylene / suit wall folds on its own file when present and
# falls back to the aluminium per-element kernel (flagged indicative) when not.
_GCR_THINWALL_KERNEL_PERELEM_MATERIAL = {
    "polyethylene": Path(__file__).with_name("data") / "gcr_thinwall_kernel_perelem_poly.json",
    "evasuit":      Path(__file__).with_name("data") / "gcr_thinwall_kernel_perelem_eva.json",
    # water (2026-12-20, file-gated: built by paper/run_perelem_material.sh water +
    # paper/kernel_floor_probe.py --material water; absent -> Al fallback, amber)
    "water":        Path(__file__).with_name("data") / "gcr_thinwall_kernel_perelem_water.json",
}


def _has_perelem_material_kernel(material: str) -> bool:
    path = _GCR_THINWALL_KERNEL_PERELEM_MATERIAL.get(material)
    return bool(path and path.exists())


@functools.lru_cache(maxsize=None)
def _load_gcr_thinwall_kernel_perelem_material(material: str) -> dict:
    with open(_GCR_THINWALL_KERNEL_PERELEM_MATERIAL[material]) as fh:
        return json.load(fh)

# Wall materials that fold against each material-specific kernel. The EVA kernel is
# built through the EVASuit laminate and absorbs the thin LCVG liner via areal
# density, so both suit layers count as its calibration family.
_GCR_KERNEL_FAMILIES = {"evasuit": ("evasuit", "lcvg")}
# A material kernel folds a design only when its family fills this share of the column.
GCR_MATERIAL_MIN_FRACTION = 0.8


def _has_gcr_kernel(material: str) -> bool:
    path = _GCR_THINWALL_KERNELS.get(material)
    return bool(path and path.exists())


@functools.lru_cache(maxsize=None)
def _load_gcr_thinwall_kernel(material: str = "aluminium") -> dict:
    """Thin-wall GCR response kernel for a calibration material. Falls back to the
    aluminium kernel when the requested material has no kernel file yet; callers gate
    whether that fallback counts as calibrated (see _gcr_thinwall_calibrated)."""
    with open(_gcr_thinwall_kernel_path(material)) as fh:
        return json.load(fh)


def _gcr_thinwall_kernel_path(material: str = "aluminium") -> Path:
    """The kernel file _load_gcr_thinwall_kernel actually reads for `material`."""
    path = _GCR_THINWALL_KERNELS.get(material) or _GCR_THINWALL_KERNELS["aluminium"]
    if not path.exists():
        path = _GCR_THINWALL_KERNELS["aluminium"]
    return path


def _gcr_kernel_grid(material: str) -> tuple:
    """(min, max) areal density [g/cm^2] of the kernel fold_gcr_thinwall would load
    for `material` under the active model (same dispatch as the fold)."""
    pe = current_model().perelement == "perelement"
    if pe and _has_perelem_material_kernel(material):
        K = _load_gcr_thinwall_kernel_perelem_material(material)
    elif pe and _has_perelem_kernel():
        K = _load_gcr_thinwall_kernel_perelem()
    else:
        K = _load_gcr_thinwall_kernel(material)
    g = [p["wall_gcm2"] for p in K["points"]]
    return float(min(g)), float(max(g))


def _in_grid(ad: float, lo: float, hi: float) -> bool:
    """lo <= ad <= hi, allowing for rounding in thickness x density (a 200 g/cm2
    wall can sum to 200.00000000000003)."""
    tol = 1e-9 * max(abs(hi), 1.0)
    return lo - tol <= ad <= hi + tol


def _gcr_calibration_material(spec) -> str:
    """Which thin-wall kernel this design folds against. A material kernel (the suit
    laminate, polyethylene) is used only when it is shipped, its family makes up
    >= GCR_MATERIAL_MIN_FRACTION of the WHOLE column (walls + any buried overburden,
    the same column the fold's areal density uses) and that areal density lies inside
    the kernel's anchor grid -- the rule _spe_kernel_material applies on the SPE side.
    Everything else folds against aluminium. (Review 2026-12-08: the old any-wall rule
    sent an Al dome with a 0.5 cm suit liner onto the 0-1 g/cm2 EVA kernel, which
    clamped and read +28%, and a 3% poly liner onto the poly kernel.)"""
    if not getattr(spec, "walls", None):
        return "aluminium"
    ad = spec.areal_density_gcm2()
    for material in ("evasuit", "polyethylene", "water"):
        if not (_has_gcr_kernel(material) or _has_perelem_material_kernel(material)):
            continue
        family = _GCR_KERNEL_FAMILIES.get(material, (material,))
        if _column_family_fraction(spec, family) < GCR_MATERIAL_MIN_FRACTION:
            continue
        lo, hi = _gcr_kernel_grid(material)
        if _in_grid(ad, lo, hi):
            return material
    return "aluminium"


def _column_family_fraction(spec, family) -> float:
    """Fraction of the design's areal-density column (walls + any buried overburden,
    the column areal_density_gcm2 sums) made of the materials in `family`. Shared by
    the GCR and SPE kernel dispatch so the two cannot drift apart again."""
    from .spec import MATERIALS
    tot = fam = 0.0
    for w in spec.walls:
        ad = MATERIALS[w.material]["density"] * w.thickness_cm
        tot += ad
        if w.material in family:
            fam += ad
    if getattr(spec, "shape", None) == "buried":
        ad = MATERIALS["regolith"]["density"] * spec.burial_depth_cm
        tot += ad
        if "regolith" in family:
            fam += ad
    return fam / tot if tot else 0.0


def _calibration_areal_fraction(spec, material: str) -> float:
    """Fraction of the column (walls + buried overburden) belonging to the kernel's
    calibration family (aluminium; or the suit laminate for the EVA kernel, which
    folds LCVG in via areal density). 1.0 when the family fills the column; lower for
    mixed or buried columns, which still fold but are flagged indicative (the R(E)
    transport was measured through the calibration material alone)."""
    return _column_family_fraction(spec, _GCR_KERNEL_FAMILIES.get(material, (material,)))


def _perelement_abundances(phi_MV: float) -> dict:
    """Per-element kernel species abundances (relative to H) at phi_MV: each ion's
    Voronoi-assigned Matthiae element sum, mirroring kernel_gen.config.
    species_perelement but evaluated with the ACTIVE model's make_source module."""
    from .kernel_gen import config as _kc
    ms = _load_make_source()
    assign = _kc._perelement_assignment()
    return {name: sum(ms.mattia_element_abundance(zz, phi_MV) for zz in assign[z])
            for name, z, _a in _kc.PERELEMENT_IONS}


def _thinwall_fold_point(point: dict, phi_MV: float, organs: list) -> dict:
    """Fold ONE areal-density anchor against the true free-field GCR flux.

    R (=D/Phi_ff) [Gy*cm^2] x calibrated free-field species flux [/cm^2/s] -> dose rate,
    summed over the per-nucleon spectrum (each node carries the LIS integral over its
    geometric-mean energy bin, computed by the same _raw_gcr_integral the GCR flux model
    uses). Returns per-organ absorbed (Gy/s) & ICRP dose-eq (Sv/s) rates, the dose-eq
    variance, and each species' wT-weighted effective-dose and absorbed contribution."""
    calib = _calibration_factor()
    HI = {k: 0.0 for k, _w in organs}          # ICRP dose-eq rate  (Sv/s)
    HD = {k: 0.0 for k, _w in organs}          # absorbed dose rate (Gy/s)
    HIvar = {k: 0.0 for k, _w in organs}
    Evar = 0.0                                  # effective-dose variance (see below)
    # Kernels built before 2026-11-16 stored Rsem from the POPULATION sd (pstdev)
    # over a handful of seeds (4 per anchor), which understates the SEM by
    # sqrt(n/(n-1)) = 1.15 at n=4. Correct it here unless the kernel says it used the
    # sample sd. Variances scale by n/(n-1).
    n_seeds = int(point.get("seeds") or 0)
    bessel = (n_seeds / (n_seeds - 1)
              if n_seeds > 1 and point.get("sem_estimator") != "sample" else 1.0)
    # The kernel's per-node R (=D/Phi_ff) is pure transport response -- it does NOT
    # depend on the incident spectrum, which enters only through fw below. So the
    # per-element model needs NO kernel regeneration: the per-node SHAPE already
    # comes live from _raw_gcr_integral (Matthiae-aware), and the only remaining
    # spectrum-side input baked in the JSON is the ABUNDANCE. When the Matthiae model
    # is active, take abundances from the live model instead of the (proton-clone)
    # JSON, so a thin-wall depth re-gate is a pure re-fold of the EXISTING kernel.
    ab_override = None
    if current_model().perelement == "matthia2013":
        ab_override = {t[0]: t[4] for t in matthia_composition(phi_MV)}
    elif current_model().perelement == "perelement":
        # Per-element kernel: the JSON abundances were baked at the generation phi
        # (400 MV). Abundance relative to H varies with solar phase (He/H 0.094 ->
        # 0.120 from phi 400 -> 1100), so recompute it live at phi_MV with the same
        # Voronoi neighbourhood sums as kernel_gen.config.species_perelement. At
        # phi=400 this reproduces the baked values exactly. (Before 2026-11-16 the
        # baked phi=400 values were used at every phase.)
        ab_override = _perelement_abundances(phi_MV)
    per_species = {}
    for name, sp in point["species"].items():
        z, a = sp["z"], sp["a"]
        ab = ab_override[name] if ab_override and name in ab_override else sp["abundance"]
        nd = sp["nodes_pernuc_mev"]
        edges = ([nd[0]] + [math.sqrt(nd[j] * nd[j + 1]) for j in range(len(nd) - 1)]
                 + [nd[-1]])
        fw = [ab * calib * _raw_gcr_integral(z, a, phi_MV, edges[j], edges[j + 1], n=400)
              for j in range(len(nd))]
        spE = spD = 0.0
        # The organ shells are scored in the SAME runs (same primaries, nested
        # phantom), so their errors are positively correlated: combine shells
        # LINEARLY per (species, node) -- the conservative fully-correlated bound --
        # then in quadrature across nodes and species, which are independent runs.
        # (Before 2026-11-16 shells were summed in quadrature as if independent,
        # understating the effective-dose SEM by up to ~2x.)
        sig_node = [0.0] * len(nd)
        for k, wT in organs:
            Ri, Si, Rd = sp["R"][k]["I"], sp["Rsem"][k]["I"], sp["R"][k]["D"]
            hi = sum(Ri[j] * fw[j] for j in range(len(nd)))
            hd = sum(Rd[j] * fw[j] for j in range(len(nd)))
            var = bessel * sum((Si[j] * fw[j]) ** 2 for j in range(len(nd)))
            HI[k] += hi; HD[k] += hd; HIvar[k] += var
            spE += wT * hi; spD += wT * hd
            for j in range(len(nd)):
                sig_node[j] += wT * Si[j] * fw[j]
        Evar += bessel * sum(x * x for x in sig_node)
        per_species[name] = {"E_sv_s": spE, "D_gy_s": spD, "flux_cm2_s": sum(fw),
                             "particle": sp["particle"], "group": sp["group"]}
    return {"HI": HI, "HD": HD, "HIvar": HIvar, "Evar": Evar, "per_species": per_species}


def fold_gcr_thinwall(spec, phi_MV: float = 400.0, material: Optional[str] = None,
                      vacuum: bool = False) -> dict:
    """Thin-wall phantom-matched GCR fold, interpolated to the design's areal density.

    Folds each aluminium anchor (pure arithmetic, no MC) at phi_MV, then interpolates
    the per-organ dose rates and per-species contributions between the bracketing
    anchors. Interpolation is geometric in log(areal density) — dose falls off with
    shielding as a power law, so a log-log fit tracks the physics far better than a
    straight line. It does NOT make the hand-off to the flood seamless: the measured
    kernel->flood step at the ~19 g/cm2 gate is ~1.09x (headline_context.GATE_STEP,
    1.092: floor-lifted kernel 207.9 -> flood ~227 mSv/yr at CAL 1.0; see areal_density_confidence). (Zero-valued endpoints, e.g. a penetration-gated node,
    fall back to linear.) Below the thinnest / above the thickest anchor it clamps to
    the end anchor (the regime gate keeps callers inside the measured band). Returns
    the whole-body effective absorbed rate (Gy/s), effective dose-eq rate (Sv/s) and
    its standard error, per-organ rows, the per-species breakdown, and the GCR model
    and kernel file the fold ran on.

    The fold runs under its own model -- the active configuration with the kernel's
    validated rigidity LIS form -- scoped to this call; it no longer leaves that form
    (or a reset per-element model) behind in the process for the next flood run."""
    material = material or _gcr_calibration_material(spec)
    model = dataclasses.replace(current_model(), lis_form=KERNEL_LIS_FORM)
    # Per-element model is a model-keyed kernel override (see
    # _GCR_THINWALL_KERNEL_PERELEM). Use it only when requested AND built; the
    # kernel and the LIS model must stay consistent -- a per-element spectrum
    # (single-element _raw_gcr_integral) folded on a 5-ion kernel, or vice versa,
    # would double- or under-count a band -- so if the file is absent the fold uses
    # the non-perelement spectrum and falls back to the material kernel.
    if model.perelement == "perelement" and _has_perelem_material_kernel(material):
        kernel_path = _GCR_THINWALL_KERNEL_PERELEM_MATERIAL[material]
        K = _load_gcr_thinwall_kernel_perelem_material(material)
    elif model.perelement == "perelement" and _has_perelem_kernel():
        kernel_path = _GCR_THINWALL_KERNEL_PERELEM
        K = _load_gcr_thinwall_kernel_perelem()
    else:
        if model.perelement == "perelement":
            model = dataclasses.replace(model, perelement="none")
        kernel_path = _gcr_thinwall_kernel_path(material)
        K = _load_gcr_thinwall_kernel(material)
    if vacuum:
        # Orbit: no regolith under the module, so fold the kernel as transported in
        # vacuum -- the *_prefloor.json backup kept when the floor lift was promoted
        # (2026-12-14). A kernel that never carried a lift is already vacuum.
        kernel_path, K = _vacuum_kernel(kernel_path, K)
    organs = K["meta"]["organs"]
    # Interpolation below assumes anchors are in ascending areal density. Kernels
    # do not all store them sorted -- the EVA kernel puts the 0.0 bare-phantom
    # anchor first, the Si-corrected Al kernel appends it last -- so sort here
    # rather than trust the file order. (An unsorted grid made every design clamp
    # to grid[-1]=0.0 and read the UNSHIELDED anchor at all depths.)
    pts = sorted(K["points"], key=lambda p: p["wall_gcm2"])
    grid = [p["wall_gcm2"] for p in pts]
    ad = spec.areal_density_gcm2()
    with use_model(model):
        folded = [_thinwall_fold_point(p, phi_MV, organs) for p in pts]

    if ad <= grid[0]:
        lo = hi = 0; t = 0.0
    elif ad >= grid[-1]:
        lo = hi = len(grid) - 1; t = 0.0
    else:
        hi = next(j for j in range(len(grid)) if grid[j] >= ad)
        lo = hi - 1
        if grid[lo] > 0.0:
            t = (math.log(ad) - math.log(grid[lo])) / (math.log(grid[hi]) - math.log(grid[lo]))
        else:
            # Zero-areal anchor (the bare-phantom reference in the EVA grid): the
            # log map is singular at 0, so bracket this cell linearly in areal density.
            t = (ad - grid[lo]) / (grid[hi] - grid[lo])

    def ip(fa, fb):
        if fa > 0.0 and fb > 0.0:
            return fa * (fb / fa) ** t
        return fa + t * (fb - fa)

    D_eff = E = 0.0
    rows = []
    for k, wT in organs:
        Hd = ip(folded[lo]["HD"][k], folded[hi]["HD"][k])
        Hi = ip(folded[lo]["HI"][k], folded[hi]["HI"][k])
        D_eff += wT * Hd; E += wT * Hi
        rows.append({"shell": k, "wT": wT, "absorbed_gy_s": Hd, "doseeq_sv_s": Hi})

    # Effective-dose variance (review 2026-12-08 #6). The anchors are independent
    # MC runs; ip() is E = E_lo^(1-t) E_hi^t, so the relative errors propagate as
    # r^2 = (1-t)^2 r_lo^2 + t^2 r_hi^2 (linear blend: var = (1-t)^2 v_lo + t^2 v_hi).
    # The old ip() of the two variances overstated the error mid-interval (<=1.38x).
    E_lo = sum(wT * folded[lo]["HI"][k] for k, wT in organs)
    E_hi = sum(wT * folded[hi]["HI"][k] for k, wT in organs)
    v_lo, v_hi = folded[lo]["Evar"], folded[hi]["Evar"]
    if lo == hi:
        Evar = v_lo
    elif E_lo > 0.0 and E_hi > 0.0:
        r2 = (1 - t) ** 2 * v_lo / E_lo ** 2 + t ** 2 * v_hi / E_hi ** 2
        Evar = r2 * E * E
    else:
        Evar = (1 - t) ** 2 * v_lo + t ** 2 * v_hi

    per_species = {}
    names = folded[lo]["per_species"].keys()
    for name in names:
        a0, a1 = folded[lo]["per_species"][name], folded[hi]["per_species"][name]
        per_species[name] = {
            "E_sv_s": ip(a0["E_sv_s"], a1["E_sv_s"]),
            "D_gy_s": ip(a0["D_gy_s"], a1["D_gy_s"]),
            "flux_cm2_s": ip(a0["flux_cm2_s"], a1["flux_cm2_s"]),
            "particle": a0["particle"], "group": a0["group"]}

    return {"D_eff_gy_s": D_eff, "E_sv_s": E, "sem_E_sv_s": math.sqrt(Evar),
            "rows": rows, "per_species": per_species,
            "flux_cm2_s": sum(s["flux_cm2_s"] for s in per_species.values()),
            "areal_gcm2": ad, "model": model, "kernel_path": kernel_path}


# Orbit hand-off (USER DECISION 2026-12-19). In orbit there is no regolith, so the
# kernel needs no floor: it is the vacuum kernel x 2(1-f), exact for its geometry,
# and its Al / poly anchors run to 50 g/cm2. The flood's surface-tuned normalisation
# buys nothing there, and station walls are mostly below 50, so orbit designs stay
# on the kernel up to its top anchor. Pooled PC orbit check (2026-12-18): flood /
# kernel ~0.96 at CAL 1.0, flat with depth (headline_context.ORBIT_GATE_STEP).
ORBIT_CROSSOVER_GCM2 = 50.0


def gcr_crossover_gcm2(spec, orbit: bool = False) -> float:
    """The kernel<->flood hand-off areal density for this design: the kernel meta
    crossover (19 g/cm2) on the surface, ORBIT_CROSSOVER_GCM2 in orbit."""
    if orbit:
        return ORBIT_CROSSOVER_GCM2
    K = _load_gcr_thinwall_kernel(_gcr_calibration_material(spec))
    return float(K["meta"]["crossover_gcm2"])


def _gcr_thinwall_applies(spec, orbit: bool = False) -> bool:
    """True when the design is in the thin-wall direct-transmission regime (areal
    density below the crossover), so the phantom-matched fold -- not the broad
    flood MC -- is the valid normalisation. Above the crossover the flood path stands.
    orbit=True moves the crossover to ORBIT_CROSSOVER_GCM2."""
    return spec.areal_density_gcm2() < gcr_crossover_gcm2(spec, orbit)


def areal_density_confidence(ad_gcm2: float, orbit: bool = False) -> dict:
    """How much to trust the displayed GCR effective-dose headline at this wall
    areal density, from the measured OLTARIS-Al cross-check map (memory
    crossover-discontinuity). Trust is governed by where the design sits relative
    to the ~19 g/cm^2 kernel<->flood crossover:

      * ad >= 40    -> HIGH: the flood MC path, the tool's cleanest regime; its
                       Matthiae input field reproduces measured PAMELA solar-min
                       protons, and published codes span ~210-320 mSv/yr there.
                       (The pre-2026-10-27 "~1.1x OLTARIS" agreement came from a
                       compensating pin+heavy-ion pair, now removed.)
      * ad <= 12    -> MEDIUM: thin-wall kernel regime. 2026-12-14 floor lift:
                       E@10 197.9 -> 230.4 = ~1.0x OLTARIS-Al (OLTARIS-Al
                       ~228 at 10 g/cm^2; 0.87x before the lift).
      * 12 < ad < 40 -> LOW: straddles the 19 g/cm^2 kernel/flood handoff. The
                       kernel side is measured (floor-lifted 2026-12-14, E 207.9
                       mSv/yr at 19 g/cm^2) and the flood skin headline is ~227
                       there at CAL 1.0, so crossing the gate the headline steps
                       UP 1.092x (GATE_STEP). (The old "kernel 0.52x vs flood 2.6x,
                       2-3x off" figures predate the 2026-10 fixes and are retired.)

    Returns {level, label, message} for a GUI banner. Purely advisory -- it
    changes no computed dose. Boundaries are soft engineering cut points, not
    physics edges; treat a design near a boundary as the lower-confidence side.

    orbit=True: the orbit hand-off is at ORBIT_CROSSOVER_GCM2 (50) and both engines
    are candidate there (no external orbit benchmark beyond the Shavers RSA check),
    so the level is MEDIUM on either side; near-50 is flagged by the near-gate flag."""
    if orbit:
        if ad_gcm2 < ORBIT_CROSSOVER_GCM2:
            return {"level": "medium", "label": "orbit, thin-wall kernel",
                    "message": ("Orbit: the no-ground thin-wall kernel is used up to "
                                f"{ORBIT_CROSSOVER_GCM2:.0f} g/cm^2 (full sky less the "
                                "Moon's share). It reads 0.8-0.9x the Shavers 2024 "
                                "Geant4 benchmark for free space; the orbit flood "
                                "reads about 0.96x the kernel at the hand-off.")}
        return {"level": "medium", "label": "orbit, thick wall",
                "message": ("Orbit, thick wall: the flood Monte Carlo with the full "
                            "sky. Not yet checked against an external orbit "
                            "benchmark at this depth; treat as indicative.")}
    if ad_gcm2 >= 40.0:
        return {"level": "high", "label": "thick-wall regime (most reliable)",
                "message": ("Wall areal density is in the thick regime, where the "
                            "flood Monte Carlo is most reliable. Its GCR input "
                            "(Matthiae 2013) matches measured solar-minimum proton "
                            "spectra; the remaining uncertainty is the ~±20% spread "
                            "between published transport codes at this depth.")}
    if ad_gcm2 <= 12.0:
        return {"level": "medium", "label": "thin-wall kernel",
                "message": ("Thin-wall kernel regime, now including the regolith "
                            "ground albedo (measured 2026-12-14): about 1.0x OLTARIS "
                            "at 10 g/cm^2. The remaining uncertainty is the spread "
                            "between transport codes in the quality factor behind "
                            "thin walls and the kernel's Monte Carlo statistics "
                            "(about ±6-9%).")}
    return {"level": "low", "label": "crossover band",
            "message": ("Areal density straddles the ~19 g/cm^2 hand-off "
                        "between the thin-wall and thick-wall dose engines -- "
                        "the least-certain band. Near the hand-off the thin-wall "
                        "engine (ground albedo included) reads ~0.95x OLTARIS and "
                        "the thick-wall engine ~0.95-1.05x, so the number steps up "
                        "about 9% across the hand-off. Treat as indicative; a "
                        "clearly thicker or thinner wall gives a firmer number.")}


def _gcr_fold_material(spec) -> str:
    """The material whose R(E) transport fold_gcr_thinwall ACTUALLY loads for this
    design. Under the per-element model a polyethylene / suit wall folds on its own
    per-element kernel when that file is installed; otherwise it folds on the
    aluminium per-element kernel (and is flagged indicative), even though
    _gcr_calibration_material names the material."""
    if current_model().perelement == "perelement" and _has_perelem_kernel():
        material = _gcr_calibration_material(spec)
        return material if _has_perelem_material_kernel(material) else "aluminium"
    return _gcr_calibration_material(spec)


@functools.lru_cache(maxsize=None)
def _load_kernel_file(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _vacuum_kernel(kernel_path: Path, K: dict):
    """(path, kernel) without the regolith-albedo floor lift. A lifted kernel
    (meta.floor_lift present) is swapped for its <stem>_prefloor.json sibling; a
    lifted kernel whose backup is missing raises rather than silently folding the
    surface albedo into an orbit dose."""
    if not K.get("meta", {}).get("floor_lift"):
        return kernel_path, K
    pre = kernel_path.with_name(kernel_path.stem + "_prefloor.json")
    if not pre.exists():
        raise FileNotFoundError(
            f"{kernel_path.name} carries a regolith floor lift but {pre.name} (the "
            "vacuum kernel an orbit fold needs) is missing")
    Kp = _load_kernel_file(str(pre))
    if Kp.get("meta", {}).get("floor_lift"):
        raise ValueError(f"{pre.name} still carries a floor lift")
    return pre, Kp


def gcr_floor_lift(spec) -> Optional[str]:
    """Regolith-albedo status of the thin-wall kernel this design folds on:
    'measured' (the material's own lift from paper/kernel_floor_probe.py: Al
    promoted 2026-12-14, poly / EVA once their option-B probe is promoted),
    'transferred' (poly / EVA: the Al-measured lift applied node by node --
    indicative) or None (kernel in vacuum,
    e.g. the legacy lumped kernels)."""
    material = _gcr_fold_material(spec)
    pe = current_model().perelement == "perelement"
    if pe and _has_perelem_material_kernel(material):
        K = _load_gcr_thinwall_kernel_perelem_material(material)
    elif pe and _has_perelem_kernel():
        K = _load_gcr_thinwall_kernel_perelem()
    else:
        K = _load_gcr_thinwall_kernel(material)
    status = str(K.get("meta", {}).get("floor_lift", {}).get("status", ""))
    if status.startswith("PROMOTED"):
        return "measured"
    if status.startswith("INDICATIVE"):
        return "transferred"
    return None


def _gcr_thinwall_calibrated(spec, orbit: bool = False) -> bool:
    """True when the thin-wall fold sits squarely on its calibration: in-regime AND the
    wall is dominated by the material the loaded kernel was transported through
    (aluminium; or polyethylene / the suit laminate only when their own kernel is the
    one folded -- not under the aluminium-only per-element kernel). A mixed / off-
    material thin wall still folds but is flagged indicative, mirroring
    _spe_kernel_calibrated on the shielding side."""
    material = _gcr_fold_material(spec)
    lo, hi = _gcr_kernel_grid(material)
    return (_gcr_thinwall_applies(spec, orbit)
            and _in_grid(spec.areal_density_gcm2(), lo, hi)  # no end-anchor clamp
            and _calibration_areal_fraction(spec, material) >= GCR_MATERIAL_MIN_FRACTION)


def assess_gcr_thinwall(spec, mission_days: float = 365.0,
                        phi_MV: float = 400.0,
                        horizon_deg: float = 0.0,
                        orbit: bool = False,
                        moon_block: float = 0.0) -> Optional[DoseAssessment]:
    """Thin-wall phantom-matched effective dose as a DoseAssessment (drops into the
    same GCR display path as the flood assessment).

    The folded whole-body effective dose is carried by setting the assessment's
    absorbed-dose rate to the wT-weighted effective absorbed rate and its quality
    factor to the emergent E/D_eff, so annual_msv == the ICRP-60 effective dose and
    annual_mgy == the effective absorbed dose. regime='thinwall' marks it for the GUI;
    neutron_fraction is None (the thin-wall kernel carries no neutron-lineage twin).

    horizon_deg > 0 scales every rate and flux by f_open = 1 - sin(alpha), an
    ANALYTIC factor: the kernel was transported under the open sky. Below the ~19
    g/cm^2 gate the wall attenuation barely depends on slant, so the masked rays
    carried their solid-angle share of the dose (the flood A/B matched 1 - sin alpha
    on dome al19/al54, 2026-12-03). It is untested on the kernel itself and the GUI
    shows it as indicative. Stamped horizon_deg in the provenance.

    orbit=True (free-flying module): folds the vacuum (no floor-lift)
    kernel and scales by 2(1 - moon_block). Exact for the kernel's geometry -- a
    spherical shell around concentric organ shells, no ground -- since the 4pi
    sky is two mirror-image 2pi skies. Not combinable with a horizon."""
    h = float(horizon_deg or 0.0)
    if orbit and h:
        raise ValueError("orbit and a site horizon are mutually exclusive")
    f = fold_gcr_thinwall(spec, phi_MV, vacuum=orbit)
    fo = orbit_sky_factor(moon_block) if orbit else (sky_open_fraction(h) if h else 1.0)
    D_eff, E = f["D_eff_gy_s"] * fo, f["E_sv_s"] * fo
    if D_eff <= 0 or E <= 0:
        return None
    contributions = []
    for name, sp in f["per_species"].items():
        d, e = sp["D_gy_s"] * fo, sp["E_sv_s"] * fo
        contributions.append({
            "species": name, "particle": sp["particle"], "group": sp["group"],
            "flux_cm2_s": sp["flux_cm2_s"] * fo, "dose_rate_gy_s": d,
            "doseeq_rate_sv_s": e, "quality_factor": (e / d) if d else None,
            "dose_fraction": d / D_eff if D_eff else 0.0, "rel_err": 0.0})
    return DoseAssessment(
        real_flux_cm2_s=f["flux_cm2_s"] * fo,
        sim_fluence_cm2=0.0,
        dose_rate_gy_s=D_eff,
        quality_factor=E / D_eff,
        mission_days=mission_days,
        rel_err=(f["sem_E_sv_s"] * fo / E) if E else None,
        contributions=contributions,
        neutron_fraction=None,
        regime="thinwall",
        phi_rel_err=phi_rel_err_kernel(spec, phi_MV, orbit=orbit),
        phi_err_method="kernel refold",
        provenance=provenance(f["model"], engine="kernel",
                              kernel=f["kernel_path"].name,
                              kernel_sha=_file_digest(f["kernel_path"]),
                              **({"horizon_deg": h} if h else {}),
                              **({"orbit": True, "moon_block": float(moon_block or 0.0)}
                                 if orbit else {})),
    )


# ----------------------------------------------------------------------
# SPE proton response-kernel fold  (depth-resolved behind-shield dose)
# ----------------------------------------------------------------------
# Behind thick shielding only the hard tail of an SPE penetrates, so a direct phantom
# MC is rare-tail-starved (a flukey node once read BFO=83 mSv). The fix is the
# OLTARIS/HZETRN response-function method: precompute, once, a per-organ proton
# fluence-to-dose response R(E) [Gy*cm^2] by monoenergetic transport, then FOLD any
# event's proton spectrum against it.
#
# Since 2026-11-27 the fold uses the DEPTH kernel data/spe_proton_kernel_depth.json
# (paper/spe_depth_kernel.py): R(E) for 229 nodes 10 MeV-20 GeV at 11 aluminium
# shell depths 0-200 g/cm^2 (8 seeds, two top-up passes densifying the range
# thresholds), around the same 15 cm water organ-shell phantom as the GCR kernel.
# R is per unit FREE-FIELD scalar fluence and carries NO CAL and no flood gauge: the
# event fluence enters directly, times the scenario's sky fraction. The design's
# areal density picks the depth (log-linear between bracketing depths); between
# energy nodes R is interpolated log-log (removes the piecewise-constant bin error at
# range thresholds). It replaces the one-wall kernel (data/spe_proton_kernel.json,
# 147.5 g/cm^2 only, nodes from 430 MeV), which missed the <430 MeV protons and was
# starved at its nodes: it understated the shielded dose x2.6-82 depending on event
# (paper/spe_depth_kernel_report.txt). That kernel is kept for fold_spe_onewall
# (report / regression only).
_SPE_KERNEL_PATH = Path(__file__).with_name("data") / "spe_proton_kernel.json"
_SPE_DEPTH_KERNEL_PATH = Path(__file__).with_name("data") / "spe_proton_kernel_depth.json"

SPE_SKY_ISOTROPIC = 0.5    # isotropic event, Moon blocks 2 pi (default)
SPE_SKY_BEAMED = 1.0       # whole event fluence from the sky: beamed upper bound
# Wall materials folded on the Al kernel without an "indicative" flag: inorganic
# shields with Z/A 0.48-0.50 like Al (0.482), whose per-g/cm^2 proton stopping and
# nuclear attenuation are close to Al's (expected within a few percent; not measured
# here). Hydrogen-rich (polyethylene, water, suit laminate) and high-Z (titanium,
# steel) walls still fold on Al but are flagged indicative.
SPE_AL_EQUIVALENT = ("aluminium", "regolith", "concrete")
SPE_AL_EQUIVALENT_MIN_FRACTION = 0.8


@functools.lru_cache(maxsize=1)
def _load_spe_kernel() -> dict:
    with open(_SPE_KERNEL_PATH) as fh:
        return json.load(fh)


# Per-material SPE depth kernels (paper/spe_depth_kernel.py --material, run by
# paper/run_spe_material.sh): same shell geometry, phantom, nodes and scorers as the
# Al kernel, transported through the real wall material. A design whose column is
# >= SPE_AL_EQUIVALENT_MIN_FRACTION of a kernel's family, and whose areal density is
# inside that kernel's depth grid, folds on it (calibrated, not indicative). Anything
# else -- file absent, mixed column, or a wall thicker than the material grid (poly
# 0-200 g/cm^2 since the 2026-12-09 extension, paper/run_spe_poly_extend.sh; the
# 0-75 kernel is kept as spe_proton_kernel_depth_poly_pre_ext.json) -- folds on the
# Al kernel exactly as before.
_SPE_DEPTH_KERNEL_MATERIAL = {
    "polyethylene": Path(__file__).with_name("data") / "spe_proton_kernel_depth_poly.json",
    "evasuit":      Path(__file__).with_name("data") / "spe_proton_kernel_depth_eva.json",
    # water 0-200 g/cm^2 (extended 2026-12-26, paper/run_spe_extend.sh; the 0-75 kernel
    # is kept as spe_proton_kernel_depth_water_pre_ext.json). Caveat: Aug-1972 behind
    # 100-200 g/cm^2 has a statistical uncertainty of about 12-27%, and the energy-grid
    # (thinning) check is not met at 100 and 200 g/cm^2. Feb-1956 / Oct-1989 are fine.
    "water":        Path(__file__).with_name("data") / "spe_proton_kernel_depth_water.json",
}
_SPE_KERNEL_FAMILIES = {"polyethylene": ("polyethylene",), "evasuit": ("evasuit", "lcvg"),
                        "water": ("water",)}


def _spe_depth_kernel_path(material: str = "aluminium") -> Path:
    return (_SPE_DEPTH_KERNEL_PATH if material == "aluminium"
            else _SPE_DEPTH_KERNEL_MATERIAL[material])


def _has_spe_material_kernel(material: str) -> bool:
    path = _SPE_DEPTH_KERNEL_MATERIAL.get(material)
    return bool(path and path.exists())


@functools.lru_cache(maxsize=None)
def _load_spe_depth_kernel(material: str = "aluminium") -> dict:
    with open(_spe_depth_kernel_path(material)) as fh:
        return json.load(fh)


def _spe_dNdE(E: float, r0: float, e0: Optional[float]) -> float:
    """LEGACY differential proton spectrum dN/dE (the shipped default is the
    Koldobskiy et al. 2021 fit, make_source.k2021_dNdE).

    King (1974) exp-in-RIGIDITY, dN/dR ~ exp(-R/R0); on the energy grid
    dN/dE = dN/dR * dR/dE = exp(-R/R0) * (E+mp)/R with R = sqrt(E(E+2mp)). The
    legacy exp-in-ENERGY form (dN/dE ~ exp(-E/E0)) is used only when e0 is given."""
    if e0 is not None:
        return math.exp(-E / e0)
    R = math.sqrt(E * (E + 2.0 * E0_PROTON))
    return math.exp(-R / r0) * (E + E0_PROTON) / R


def _spe_scale(event: str, r0: float, e0: Optional[float]) -> float:
    """LEGACY King path. Factor turning the _spe_dNdE shape into /cm^2/MeV: its
    integral above 30 MeV equals the event's King phi(>30 MeV) anchor.
    Below 30 MeV the same shape is extrapolated (no anchor there)."""
    ms = _load_make_source()
    lo, hi, n = 30.0, 25000.0, 40000
    grid = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
    f = [_spe_dNdE(e, r0, e0) for e in grid]
    tot30 = sum(0.5 * (f[i] + f[i + 1]) * (grid[i + 1] - grid[i]) for i in range(n - 1))
    return ms.spe_integral_fluence(event, "king") / tot30


def _spe_bin_fluence(event: str, r0: float, e0: Optional[float],
                     edges: list) -> list:
    """Event proton fluence [/cm^2] integrated into each kernel energy bin
    (shape normalised to the >30 MeV anchor, see _spe_scale)."""
    scale = _spe_scale(event, r0, e0)

    def integ(a: float, b: float) -> float:
        m = 600
        g = [a * (b / a) ** (i / (m - 1)) for i in range(m)]
        return scale * sum(
            0.5 * (_spe_dNdE(g[i], r0, e0) + _spe_dNdE(g[i + 1], r0, e0))
            * (g[i + 1] - g[i]) for i in range(m - 1))

    return [integ(edges[j], edges[j + 1]) for j in range(len(edges) - 1)]


def _spe_model(scenario) -> tuple:
    """(model, r0_MV, e0_MeV) of a scenario's spectrum. K2021 is the default; an
    explicit r0_MV or e0_MeV, or spectrum="king", selects the LEGACY King form
    (r0 then defaults to the event's SPE_EVENTS R0)."""
    ms = _load_make_source()
    e0 = getattr(scenario, "e0_MeV", None)
    r0 = getattr(scenario, "r0_MV", None)
    model = getattr(scenario, "spectrum", ms.SPE_SPECTRUM_DEFAULT) or ms.SPE_SPECTRUM_DEFAULT
    if e0 is not None or r0 is not None or model == "king":
        return "king", float(r0 or ms.SPE_EVENTS[scenario.event][0]), e0
    return "k2021", None, None


@functools.lru_cache(maxsize=32)
def _spe_loglog_weights(event: str, r0: Optional[float], e0: Optional[float],
                        nodes: tuple, m: int = 48, model: str = "king",
                        gle: Optional[int] = None) -> tuple:
    """Per node-interval quadrature ((t_k, w_k), ...): event fluence w_k [/cm^2] at
    fractional log-E position t_k between nodes j and j+1 (mirrors
    paper/spe_depth_kernel.loglog_weights).  model "k2021": w_k is the exact
    Koldobskiy et al. 2021 fluence in the sub-bin, F(>g_k) - F(>g_k+1); model "king":
    the legacy King shape scaled to the >30 MeV anchor (midpoint rule).
    gle (k2021 only): that one GLE's fluence instead of the event sum; the per-GLE
    weights add up to the event's exactly."""
    ms = _load_make_source()
    k2021 = model == "k2021"
    if gle is not None and not k2021:
        raise ValueError("per-GLE weights exist only for the k2021 spectrum")
    scale = None if k2021 else _spe_scale(event, r0, e0)

    def F_of(x):
        if gle is None:
            return ms.k2021_integral(event, x)
        return ms.k2021_gle_integral(ms._proton_rigidity_MV(x) / 1000.0, gle)
    out = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        g = [a * (b / a) ** (k / m) for k in range(m + 1)]
        F = [F_of(x) for x in g] if k2021 else None
        pts = []
        for k in range(m):
            e = math.sqrt(g[k] * g[k + 1])
            w = (F[k] - F[k + 1]) if k2021 else scale * _spe_dNdE(e, r0, e0) * (g[k + 1] - g[k])
            pts.append((math.log(e / a) / math.log(b / a), w))
        out.append(tuple(pts))
    return tuple(out)


def _spe_depth_point(K: dict, wall: float) -> dict:
    """R/Rsem at areal density `wall`: log-linear in depth between the bracketing
    kernel depths (linear where either end is zero); MC errors of the two depths
    combine in quadrature with the interpolation weights. Raises ValueError outside
    the kernel grid (mirrors paper/spe_depth_kernel.interp_point).
    NOT used for doses between kernel depths: a fold of this per-node blend reads
    LOW mid-interval; fold_spe uses _spe_depth_interp (fold, then interpolate)."""
    pts = sorted(K["H"]["points"], key=lambda p: p["wall_gcm2"])
    ws = [p["wall_gcm2"] for p in pts]
    if not ws[0] <= wall <= ws[-1]:
        raise ValueError(f"wall {wall:g} outside SPE kernel grid {ws[0]:g}-{ws[-1]:g} g/cm2")
    for p in pts:
        if p["wall_gcm2"] == wall:
            return {"R": p["R"], "Rsem": p["Rsem"]}
    i = next(k for k in range(1, len(ws)) if ws[k] > wall)
    a, b = pts[i - 1], pts[i]
    t = (wall - ws[i - 1]) / (ws[i] - ws[i - 1])

    def mix(x, y):
        if x > 0 and y > 0:
            return math.exp((1 - t) * math.log(x) + t * math.log(y))
        return (1 - t) * x + t * y

    out = {"R": {}, "Rsem": {}}
    for o in a["R"]:
        out["R"][o] = {q: [mix(x, y) for x, y in zip(a["R"][o][q], b["R"][o][q])]
                       for q in a["R"][o]}
        out["Rsem"][o] = {q: [math.hypot((1 - t) * x, t * y) for x, y in
                              zip(a["Rsem"][o][q], b["Rsem"][o][q])] for q in a["Rsem"][o]}
    return out


def _pchip_eval(xs: list, ys: list, x: float) -> float:
    """Monotone piecewise-cubic Hermite (Fritsch-Carlson, the scipy PchipInterpolator
    slopes) through (xs, ys) evaluated at x, xs strictly increasing, x inside."""
    n = len(xs)
    if n == 1:
        return ys[0]
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    dl = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        m = [dl[0], dl[0]]
    else:
        m = [0.0] * n
        for i in range(1, n - 1):
            if dl[i - 1] * dl[i] > 0:
                w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / dl[i - 1] + w2 / dl[i])

        def end(h0, h1, d0, d1):
            v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            if v * d0 <= 0:
                return 0.0
            if d0 * d1 <= 0 and abs(v) > 3 * abs(d0):
                return 3 * d0
            return v

        m[0] = end(h[0], h[1], dl[0], dl[1])
        m[-1] = end(h[-1], h[-2], dl[-1], dl[-2])
    i = max(k for k in range(n - 1) if xs[k] <= x)
    t = (x - xs[i]) / h[i]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[i + 1] + (t ** 3 - t ** 2) * h[i] * m[i + 1])


def _spe_depth_interp(K: dict, wall: float, fold_fn):
    """Fold-then-interpolate in depth (2026-12-02; replaces folding a per-node
    _spe_depth_point blend, which read mid-interval doses up to ~25-50% LOW because
    the range-threshold edge of R(E) shifts in E with depth and a log blend of two
    offset edges is too small).

    fold_fn(point) -> nested dict whose leaves are a dose or a (dose, sem) tuple. It is
    evaluated at the kernel's own depths only; each leaf is then interpolated as a
    monotone cubic (PCHIP) of ln(dose) vs ln(depth), or vs depth on the [0, first
    non-zero depth] interval. Leave-one-out on the Al/poly/EVA kernels: predicted/
    measured 0.99, rms 4% (per-node blend: 0.79-0.91, worst 0.50). The window
    [i-1, i+2] around the bracketing interval gives the same slopes as the full grid.
    A leaf that is <= 0 at a used depth falls back to linear in depth. The SEM is the
    two bracketing depths' relative SEMs combined in quadrature with the linear
    weights (the previous convention), times the interpolated dose. On a grid depth
    the fold is exact. Outside the grid -> ValueError."""
    pts = sorted(K["H"]["points"], key=lambda p: p["wall_gcm2"])
    ws = [p["wall_gcm2"] for p in pts]
    if not ws[0] <= wall <= ws[-1]:
        raise ValueError(f"wall {wall:g} outside SPE kernel grid {ws[0]:g}-{ws[-1]:g} g/cm2")
    if wall in ws:
        p = pts[ws.index(wall)]
        return fold_fn(p)
    i = next(k for k in range(1, len(ws)) if ws[k] > wall) - 1
    lo_z = ws[i] == 0.0
    idx = [k for k in range(max(0, i - 1), min(len(ws), i + 3))
           if lo_z or ws[k] > 0.0]
    F = {k: fold_fn(pts[k]) for k in idx}
    t = (wall - ws[i]) / (ws[i + 1] - ws[i])
    xs = [ws[k] if lo_z else math.log(ws[k]) for k in idx]
    x = wall if lo_z else math.log(wall)

    def val(leaf):
        return leaf[0] if isinstance(leaf, tuple) else leaf

    def interp(leaves: dict):
        v = {k: val(leaves[k]) for k in idx}
        if all(v[k] > 0 for k in idx):
            d = math.exp(_pchip_eval(xs, [math.log(v[k]) for k in idx], x))
        else:
            d = (1 - t) * v[i] + t * v[i + 1]
        if not isinstance(leaves[i], tuple):
            return d
        ra = leaves[i][1] / v[i] if v[i] else 0.0
        rb = leaves[i + 1][1] / v[i + 1] if v[i + 1] else 0.0
        return (d, d * math.hypot((1 - t) * ra, t * rb))

    def walk(nodes: dict):
        first = nodes[i]
        if isinstance(first, dict):
            return {key: walk({k: nodes[k][key] for k in idx}) for key in first}
        return interp(nodes)

    return walk(F)


def _spe_filled_links(nodes: tuple, filled) -> tuple:
    """((j, a, b, t), ...) for every node j of a wall that was not transported there
    but interpolated log-log in energy between its measured neighbours a < j < b
    ('filled_mev' in the kernel file); t is j's log-energy position between them. An
    end node with a measured neighbour on one side only is tied to that one."""
    held = set(filled or ())
    if not held:
        return ()
    meas = [j for j, e in enumerate(nodes) if e not in held]
    if not meas:
        raise ValueError("SPE kernel wall has no measured energy node")
    out = []
    for j, e in enumerate(nodes):
        if e not in held:
            continue
        a = max((m for m in meas if m < j), default=None)
        b = min((m for m in meas if m > j), default=None)
        a, b = (b if a is None else a), (a if b is None else b)
        t = 0.0 if a == b else math.log(e / nodes[a]) / math.log(nodes[b] / nodes[a])
        out.append((j, a, b, t))
    return tuple(out)


def _spe_fold_loglog(R: list, S: list, weights: tuple, links: tuple = ()) -> tuple:
    """(dose, sem) of one organ/quantity: R interpolated log-log between nodes
    (linear where an end is 0). The SEM is the linear propagation of the per-node
    MC errors S through the same interpolation (d dose / d R_j per node; nodes are
    independent runs, so they add in quadrature). A node filled in by interpolation
    (`links`, _spe_filled_links) carries no run of its own: its sensitivity is moved
    onto the two measured nodes it was built from, so one run is not counted as
    several independent ones. The dose does not depend on `links`."""
    tot = 0.0
    c = [0.0] * len(R)
    for j, pts in enumerate(weights):
        x, y = R[j], R[j + 1]
        if x > 0 and y > 0:
            lx, ly = math.log(x), math.log(y)
            for t, w in pts:
                v = w * math.exp(lx + t * (ly - lx))
                tot += v
                c[j] += v * (1 - t) / x
                c[j + 1] += v * t / y
        else:
            for t, w in pts:
                tot += w * (x + t * (y - x))
                c[j] += w * (1 - t)
                c[j + 1] += w * t
    for j, a, b, t in links:
        cj, c[j] = c[j], 0.0
        if R[j] > 0 and R[a] > 0 and R[b] > 0:       # log-log fill
            c[a] += cj * (1 - t) * R[j] / R[a]
            c[b] += cj * t * R[j] / R[b]
        else:
            c[a] += cj * (1 - t)
            c[b] += cj * t
    return tot, math.sqrt(sum((cj * sj) ** 2 for cj, sj in zip(c, S)))


def spe_kernel_depth_range(material: str = "aluminium") -> tuple:
    """(min, max) areal density [g/cm^2] the depth kernel was transported through."""
    d = _load_spe_depth_kernel(material)["meta"]["depths_gcm2"]
    return float(min(d)), float(max(d))


def _spe_family_fraction(spec, family) -> float:
    """Fraction of the SPE column (walls + any buried overburden) made of `family`."""
    return _column_family_fraction(spec, family)


def _spe_kernel_material(spec) -> str:
    """Which SPE depth kernel the design folds on: a shipped material kernel when the
    column is >= 80% its family and inside its depth grid, else aluminium. A spec
    with no wall list (bare areal-density stand-in) has no material: aluminium."""
    if not getattr(spec, "walls", None):
        return "aluminium"
    ad = spec.areal_density_gcm2()
    for material, family in _SPE_KERNEL_FAMILIES.items():
        if not _has_spe_material_kernel(material):
            continue
        if _spe_family_fraction(spec, family) < SPE_AL_EQUIVALENT_MIN_FRACTION:
            continue
        lo, hi = spe_kernel_depth_range(material)
        if _in_grid(ad, lo, hi):
            return material
    return "aluminium"


def _spe_al_equivalent_fraction(spec) -> float:
    """Fraction of the design's areal density (walls + any buried overburden, the
    same column as areal_density_gcm2) in Al-equivalent materials SPE_AL_EQUIVALENT."""
    from .spec import MATERIALS
    tot = al = 0.0
    for w in spec.walls:
        ad = MATERIALS[w.material]["density"] * w.thickness_cm
        tot += ad
        if w.material in SPE_AL_EQUIVALENT:
            al += ad
    if spec.shape == "buried":
        ad = MATERIALS["regolith"]["density"] * spec.burial_depth_cm
        tot += ad
        al += ad
    return al / tot if tot else 1.0


# Lower edge of the K2021 reconstruction: "a full reconstruction ... was performed
# in the energy range above 30 MeV" and the fits "are not recommended to be
# extrapolated to energies below 30 MeV" (Koldobskiy et al. 2021, A&A 647, A132,
# abstract and Sect. 5). The quoted Delta describes the spectrum above this only.
K2021_RANGE_MIN_MEV = 30.0


def _spe_weights_below(weights: tuple, nodes: tuple, e_max: float) -> tuple:
    """The quadrature `weights` with every sub-bin at or above e_max zeroed."""
    out = []
    for (a, b), pts in zip(zip(nodes[:-1], nodes[1:]), weights):
        out.append(tuple((t, w if a * (b / a) ** t < e_max else 0.0) for t, w in pts))
    return tuple(out)


def _spe_spectrum_uncert(event, r0, e0, nodes, model, K, depth, make_fold, shells):
    """({shell: {q: delta}}, {shell: {q: f_below}}) for a k2021 fold, else (None, None).

    delta is the K2021 fit accuracy carried LINEARLY (fully correlated) across the
    event's GLEs: sum_g D_g Delta_g / sum_g D_g, D_g that GLE's own fold at this
    depth and shell (user decision 2026-12-04: the GLE fits share the neutron-monitor
    yield function, the method and the flat low-energy error, so they do not
    average out). A one-GLE event gets its Delta unchanged. Delta is K2021's
    log-sampled mean 68% half-width of F(>R) above ~230 MV, so delta is a 1-sigma
    relative error on the dose to the extent the dose is made by that range.
    f_below is the share of the dose from protons below K2021_RANGE_MIN_MEV, where
    the fit is an extrapolation and Delta does not apply."""
    if model != "k2021":
        return None, None
    ms = _load_make_source()
    gles = ms.SPE_EVENT_GLES[event]
    keys = [(sh, q) for sh in shells for q in shells[sh]]
    if len(gles) == 1:
        d = ms.K2021_GLE[gles[0]][6] / 100.0
        delta = {sh: {q: d for q in shells[sh]} for sh in shells}
    else:
        per = {g: _spe_depth_interp(K, depth, make_fold(
                   _spe_loglog_weights(event, r0, e0, nodes, model=model, gle=g)))
               for g in gles}
        dmax = max(ms.K2021_GLE[g][6] for g in gles) / 100.0
        delta = {sh: {} for sh in shells}
        for sh, q in keys:
            tot = sum(per[g][sh][q][0] for g in gles)
            delta[sh][q] = (sum(per[g][sh][q][0] * ms.K2021_GLE[g][6] for g in gles)
                            / tot / 100.0 if tot > 0 else dmax)
    w_all = _spe_loglog_weights(event, r0, e0, nodes, model=model)
    low = _spe_depth_interp(K, depth, make_fold(
        _spe_weights_below(w_all, nodes, K2021_RANGE_MIN_MEV)))
    below = {sh: {} for sh in shells}
    for sh, q in keys:
        tot = shells[sh][q][0]
        below[sh][q] = min(max(low[sh][q][0] / tot, 0.0), 1.0) if tot > 0 else 0.0
    return delta, below


def fold_spe(scenario: SPEScenario, spec) -> dict:
    """Fold an SPE proton spectrum against the depth-resolved response kernel.

    Returns per-organ-shell {q: (dose_gy, sem_gy)} for q in D (absorbed),
    I (ICRP-60 dose-equivalent) and N (NASA/Cucinotta dose-equivalent) at the design's
    areal density, plus the event fluence folded, the characteristic rigidity and
    sky fraction used (before the horizon factor, which is returned separately:
    spe_horizon_factor), the depth the fold was evaluated at and whether that depth
    is inside the kernel grid. No CAL and no gauge: R is per unit free-field fluence,
    folded against the event's free-space omnidirectional fluence x sky fraction.
    The spectrum is the event's Koldobskiy et al. 2021 Band fit unless the scenario
    selects the legacy King form (_spe_model).

    A wall outside the kernel grid (above 200 g/cm^2) is folded at the nearest grid
    depth for reference only (in_grid False -> assess_spe marks it NOT ASSESSED; the
    clamped number OVERSTATES the dose of the thicker wall)."""
    material = _spe_kernel_material(spec)
    K = _load_spe_depth_kernel(material)
    ms = _load_make_source()
    nodes = tuple(K["meta"]["nodes_mev"])
    model, r0, e0 = _spe_model(scenario)
    hfac, hmode = spe_horizon_factor(scenario, spec)
    sky = float(getattr(scenario, "sky_fraction", SPE_SKY_ISOTROPIC)) * hfac
    lo, hi = spe_kernel_depth_range(material)
    ad = spec.areal_density_gcm2()
    depth = min(max(ad, lo), hi)
    weights = _spe_loglog_weights(scenario.event, r0, e0, nodes, model=model)

    def make_fold(wts):
        def fold_point(point):
            links = _spe_filled_links(nodes, point.get("filled_mev"))
            return {shell: {q: tuple(sky * x for x in _spe_fold_loglog(
                                point["R"][shell][q], point["Rsem"][shell][q], wts, links))
                            for q in ("D", "I", "N")}
                    for shell, _wT in K["meta"]["organs"]}
        return fold_point

    shells = _spe_depth_interp(K, depth, make_fold(weights))
    delta, below = _spe_spectrum_uncert(scenario.event, r0, e0, nodes, model, K,
                                        depth, make_fold, shells)
    folded = sky * sum(w for pts in weights for _t, w in pts)
    return {"shells": shells, "folded_cm2": folded, "r0_MV": r0,
            "sky_fraction": sky / hfac, "horizon_factor": hfac, "horizon_mode": hmode,
            "orbit": bool(getattr(scenario, "orbit", False)),
            "horizon_deg": float(getattr(scenario, "horizon_deg", 0.0) or 0.0),
            "spectrum": model,
            "spectrum_label": ms.spe_spectrum_label(scenario.event, model, r0, e0),
            "anchor_cm2": ms.spe_integral_fluence(scenario.event, model),
            "areal_gcm2": ad, "depth_gcm2": depth, "in_grid": _in_grid(ad, lo, hi),
            "kernel_material": material, "kernel_max_gcm2": hi,
            "kernel_path": _spe_depth_kernel_path(material),
            "spectrum_uncert_shells": delta, "below_fit_shells": below}


def fold_spe_onewall(scenario: SPEScenario, spec) -> dict:
    """LEGACY one-wall kernel fold (data/spe_proton_kernel.json), kept only so the
    depth-kernel report can compare against what the GUI shipped before 2026-11-27.
    Carries the CAL and the design's 1/R^2 gauge correction, exactly as before; no
    sky fraction (the old convention was 1.0). Not used for any verdict."""
    K = _load_spe_kernel()
    ms = _load_make_source()
    H = K["H"]
    N = H["nodes_mev"]
    edges = ([N[0]] + [math.sqrt(N[j] * N[j + 1]) for j in range(len(N) - 1)]
             + [N[-1]])
    e0 = getattr(scenario, "e0_MeV", None)
    r0 = getattr(scenario, "r0_MV", None) or ms.SPE_EVENTS[scenario.event][0]
    pb = _spe_bin_fluence(scenario.event, r0, e0, edges)    # King shape, as shipped then

    cal = OUTER_GAUGE_ANCHOR_CAL * _gauge_corr(spec)
    shells = {}
    for shell, _wT in K["meta"]["organs"]:
        R, S = H["R"][shell], H["Rsem"][shell]
        res = {}
        for q in ("D", "I", "N"):
            val = sum(R[q][j] * pb[j] for j in range(len(N))) * cal
            sem = math.sqrt(sum((S[q][j] * pb[j]) ** 2 for j in range(len(N)))) * cal
            res[q] = (val, sem)
        shells[shell] = res
    return {"shells": shells, "penetrating_cm2": sum(pb), "r0_MV": r0,
            "anchor_cm2": ms.spe_integral_fluence(scenario.event, "king")}


def _spe_kernel_calibrated(spec) -> bool:
    """True when the design's areal density lies inside the depth kernel's grid
    (0-200 g/cm^2 of Al-shell transport). Thicker walls are NOT ASSESSED: the fold
    would have to extrapolate in depth. Material is flagged separately
    (_spe_material_indicative), it does not withhold the verdict."""
    lo, hi = spe_kernel_depth_range(_spe_kernel_material(spec))
    return _in_grid(spec.areal_density_gcm2(), lo, hi)


def _spe_material_indicative(spec) -> bool:
    """True when the design folds on the Al kernel although less than 80% of its
    column is Al-equivalent (SPE_AL_EQUIVALENT): indicative (amber). A design folded
    on its own material kernel (_spe_kernel_material) is never indicative."""
    if _spe_kernel_material(spec) != "aluminium":
        return False
    return _spe_al_equivalent_fraction(spec) < SPE_AL_EQUIVALENT_MIN_FRACTION


# ----------------------------------------------------------------------
# Solar Particle Event assessment (acute, event-total)
# ----------------------------------------------------------------------
# Share of a shell's dose from protons below the K2021 fit range above which the
# spectrum part of the +/- is shown as a floor ("extrapolated"), not a 1-sigma.
SPE_EXTRAPOLATED_FRACTION = 0.10
# BFO = absorbed dose of the 3-6 cm water shell (holds NASA's 5 cm BFO point; volume-
# mean depth ~4.4 cm, so slightly conservative) x proton RBE 1.5 (NCRP-132, used by
# NASA-STD-3001 for the 250 mGy-Eq 30-day BFO limit).
SPE_BFO_SHELL = "mid"
SPE_BFO_RBE = 1.5

# Most-exposed skin: the production skin shell is the 0-5 mm layer averaged over the
# whole body (JAXA-style organ mean). NASA/RSA report skin at a point (Shavers et al.
# 2024), and a skin limit exists to stop local tissue reactions, so the 1500 mGy-Eq
# 30-day skin limit is judged on the upward-facing skin instead: the basal layer
# (50-100 um, near the 0.07 mm radiation-protection skin depth) of the 0-30 deg
# zenith cap, as a ratio to the body average. Measured by transport (paper/
# spe_skin_cap.py, PC run aa47d2b, r15 phantom, K2021, sky 1; +- = seed jackknife).
# Target-blind: Shavers' Oct-89 point/average ratios (x2.7 @5, x2.0 @20) are a
# check only (basal 2.41 / 2.14). Rows: (wall g/cm2, factor, 1-sigma).
#
# Fold. Every row is the basal-layer probe's BIN fold (paper/spe_skin_basal_probe.py):
# a bin-averaged response over a window bracketing the wall's range threshold, the
# 31 mono production nodes outside it. The first node-fold factors (aa47d2b) read
# the basal factor up to 15-31% HIGH where the threshold falls between nodes
# (log-log / linear-from-zero interpolation; no basal Bragg spike). Suit and Al
# 0.25/0.5/1.0: probe PC run 7240229 (10-40 MeV, 36 bins). Al 0/2/5/10/20: Al bin
# probe PC run ecfe901 (paper/run_spe_basal_probe_al.sh; bin/node 1.06 @0, 0.97 @2,
# 0.78-0.93 @5-20). Al 0 is bin too (bin/node 1.06+-0.15, i.e. no bias, wider error).
# Polyethylene 0.5/1/2/5/10/20: poly bin probe PC run 15de2bc (paper/
# run_spe_basal_probe_poly.sh; bin/node 0.70-0.86 @0.5-5, ~0.9-1.0 @10-20, body
# average bin/shipped 0.99-1.02, flat cap profiles). Its 0 g/cm2 row is the Al bare
# row: no wall, so the same transport (as the poly kernels' bare node).
SKIN_MAX_FACTOR = {
    "aluminium": {
        "feb1956": ((0.0, 3.56, 0.50), (0.25, 4.27, 0.38), (0.5, 3.21, 0.27),
                    (1.0, 2.69, 0.18), (2.0, 2.33, 0.20), (5.0, 1.82, 0.16),
                    (10.0, 1.70, 0.10), (20.0, 1.58, 0.09)),
        "oct1989": ((0.0, 3.03, 0.42), (0.25, 3.54, 0.31), (0.5, 2.96, 0.25),
                    (1.0, 2.72, 0.18), (2.0, 2.53, 0.22), (5.0, 2.10, 0.17),
                    (10.0, 1.99, 0.13), (20.0, 1.96, 0.11)),
        "aug1972": ((0.0, 4.49, 0.63), (0.25, 6.25, 0.53), (0.5, 4.45, 0.38),
                    (1.0, 3.58, 0.23), (2.0, 3.12, 0.26), (5.0, 2.42, 0.20),
                    (10.0, 2.26, 0.16), (20.0, 2.19, 0.12)),
    },
    "polyethylene": {
        "feb1956": ((0.0, 3.56, 0.50), (0.5, 2.80, 0.23), (1.0, 2.25, 0.19),
                    (2.0, 1.98, 0.18), (5.0, 1.76, 0.08), (10.0, 1.64, 0.13),
                    (20.0, 1.35, 0.10)),
        "oct1989": ((0.0, 3.03, 0.42), (0.5, 2.70, 0.22), (1.0, 2.34, 0.20),
                    (2.0, 2.18, 0.20), (5.0, 2.01, 0.09), (10.0, 1.99, 0.16),
                    (20.0, 1.54, 0.13)),
        "aug1972": ((0.0, 4.49, 0.63), (0.5, 3.77, 0.30), (1.0, 2.95, 0.24),
                    (2.0, 2.58, 0.23), (5.0, 2.28, 0.12), (10.0, 2.23, 0.19),
                    (20.0, 1.65, 0.14)),
    },
    "evasuit": {
        "feb1956": ((0.25, 3.75, 0.33),),
        "oct1989": ((0.25, 3.26, 0.30),),
        "aug1972": ((0.25, 5.25, 0.45),),
    },
}
# (material, wall) rows still from the node fold (may read high). Empty since the
# Al bin probe; kept so a future node-fold-only row is flagged, not silent.
SKIN_MAX_NODE_FOLD = frozenset()
# Walls with no basal-layer transport of their own, given another material's factor.
# Water takes the polyethylene one (nearest hydrogen-rich wall measured): provisional,
# reported as "borrowed" so the note never calls it measured.
SKIN_MAX_BORROWED = {"water": "polyethylene"}
SKIN_MAX_SPECTRUM = "k2021"   # the spectrum the factors were transported with


def skin_max_factor(depth_gcm2, event, material="aluminium", spectrum="k2021"):
    """Most-exposed / body-averaged skin dose ratio at this wall, or None where it
    was not measured (other materials, legacy King spectrum, unknown event/depth).

    Returns {"factor", "rel_err", "held", "node_fold"} (plus "borrowed", the donor
    material, for a SKIN_MAX_BORROWED wall): piecewise-linear in wall
    depth between the measured points, held flat outside them. held is "above"
    beyond the deepest point (the factor still falls with depth there, so the held
    value reads HIGH), "single" for the suit's one point, else None. node_fold is
    True when a row with weight in the result is in SKIN_MAX_NODE_FOLD."""
    if depth_gcm2 is None or spectrum != SKIN_MAX_SPECTRUM:
        return None
    donor = SKIN_MAX_BORROWED.get(material)
    if donor is not None and material not in SKIN_MAX_FACTOR:
        got = skin_max_factor(depth_gcm2, event, donor, spectrum)
        return None if got is None else {**got, "borrowed": donor}
    pts = SKIN_MAX_FACTOR.get(material, {}).get(event)
    if not pts:
        return None
    x = max(float(depth_gcm2), 0.0)
    nf = lambda *ws: any((material, w) in SKIN_MAX_NODE_FOLD for w in ws)
    if len(pts) == 1:
        w, f, s = pts[0]
        return {"factor": f, "rel_err": s / f, "held": "single", "node_fold": nf(w)}
    if x <= pts[0][0]:
        w, f, s = pts[0]
        return {"factor": f, "rel_err": s / f, "held": None, "node_fold": nf(w)}
    if x >= pts[-1][0]:
        w, f, s = pts[-1]
        return {"factor": f, "rel_err": s / f,
                "held": "above" if x > pts[-1][0] else None, "node_fold": nf(w)}
    for (x0, f0, s0), (x1, f1, s1) in zip(pts, pts[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            f = f0 + (f1 - f0) * t
            used = [w for w, wt in ((x0, 1 - t), (x1, t)) if wt > 1e-12]
            return {"factor": f, "rel_err": (s0 / f0) + ((s1 / f1) - (s0 / f0)) * t,
                    "held": None, "node_fold": nf(*used)}
    return None


@dataclass
class SPEAssessment:
    """Total dose delivered by a single solar particle event.

    Unlike DoseAssessment (a chronic dose RATE integrated over a mission), this is
    a one-off event total: the whole event's proton fluence deposits its dose over
    hours, so the verdict is against the acute 30-day BFO limit, not an annual
    rate. Same fluence normalisation as the GCR path -- dose scales linearly with
    incident fluence -- but the real scale is the event's integral fluence rather
    than a flux times mission time."""
    event_dose_gy: float            # absorbed dose for the whole event (headline shell)
    quality_factor: float
    event_fluence_cm2: float        # free-space event proton fluence above 30 MeV
    sim_fluence_cm2: float          # event fluence folded (10 MeV-20 GeV) x sky fraction
    scenario_name: str = ""
    rel_err: Optional[float] = None
    event: str = ""                 # make_source.SPE_EVENTS key (organ-depth caveat)
    # --- kernel-fold extras (depth-resolved acute dose) ------------------
    method: str = "kernel-fold"     # "kernel-fold" (folded R(E)) | "direct-mc" (legacy)
    calibrated: bool = True         # design sits in the kernel's shielded regime
    # Blood-forming organs: absorbed dose of the "mid" shell (3-6 cm water depth, the
    # kernel shell that holds NASA's 5 cm BFO point), reported in mGy-Eq = RBE x D
    # with the NCRP-132 / NASA-STD-3001 proton RBE 1.5 -- the quantity the 250 mGy-Eq
    # 30-day limit is written in (review 2026-12-08: was the 6-11 cm "deep" shell's
    # NASA-Q dose equivalent, which understated thin walls/EVA 1.3-2.2x).
    bfo_dose_gy: Optional[float] = None
    bfo_rbe: float = 1.5
    # NASA-Q effective dose of the event, sum_T w_T H_T over the five organ shells
    # (shown alongside the BFO number; not the gate).
    effective_dose_sv: Optional[float] = None
    effective_rel_err: Optional[float] = None
    # legacy 6-11 cm "deep" shell NASA-Q dose equivalent (the pre-2026-12-08 BFO)
    deep_dose_eq_sv: Optional[float] = None
    headline: str = "skin"                    # "skin" (mSv, NASA-Q H) | "bfo" (mGy-Eq)
    skin_dose_gy: Optional[float] = None      # surface (~0.1 cm) shell dose
    skin_quality_factor: Optional[float] = None
    skin_rel_err: Optional[float] = None
    areal_gcm2: Optional[float] = None        # design wall areal density
    kernel_wall_gcm2: Optional[float] = None  # depth the kernel was evaluated at
    kernel_max_gcm2: Optional[float] = None   # thickest depth in the kernel grid
    sky_fraction: float = 0.5                 # 0.5 isotropic / 1.0 beamed upper bound
    horizon_deg: float = 0.0                  # site horizon elevation (0 = open plain)
    orbit: bool = False                       # free-flying module (spe_orbit_scenario)
    horizon_factor: float = 1.0               # multiplies the sky fraction (spe_horizon_factor)
    horizon_mode: str = "open"
    material_indicative: bool = False         # <80% of the column Al-equivalent
    kernel_material: str = "aluminium"        # wall material the SPE kernel used
    spectrum: str = "k2021"                   # "k2021" (shipped) | "king" (legacy)
    spectrum_label: str = ""                  # human-readable spectrum provenance
    # K2021 spectrum-fit uncertainty of the HEADLINE shell's dose-equivalent, as a
    # fraction: each GLE's quoted Delta weighted by its dose share at this depth and
    # shell, combined linearly (fully correlated). None for the legacy King spectrum
    # (no quoted error). bfo_/skin_ are the same for those two shells.
    spectrum_uncert: Optional[float] = None
    bfo_spectrum_uncert: Optional[float] = None
    skin_spectrum_uncert: Optional[float] = None
    # share of each shell's dose-equivalent from protons below 30 MeV, where the
    # K2021 fit is extrapolated and its Delta does not apply (None for King)
    below_fit_fraction: Optional[float] = None
    bfo_below_fit_fraction: Optional[float] = None
    skin_below_fit_fraction: Optional[float] = None
    bfo_rel_err: Optional[float] = None       # BFO shell MC error (rel_err = headline shell)
    # skin in the unit of NASA's 30-day skin limit (1500 mGy-Eq = RBE x absorbed, review
    # 2026-12-08): the RBE-weighted skin shell takes the ABSORBED-dose (D) spectrum
    # uncertainty and below-fit share, not the NASA-Q (N) ones.
    skin_rbe_spectrum_uncert: Optional[float] = None
    skin_rbe_below_fit_fraction: Optional[float] = None
    # most-exposed skin = body-averaged skin x skin_max_factor (SKIN_MAX_FACTOR);
    # None where not measured (other materials, King, unknown event)
    skin_max_factor: Optional[float] = None
    skin_max_factor_rel_err: Optional[float] = None
    skin_max_held: Optional[str] = None       # see skin_max_factor()
    skin_max_node_fold: bool = False          # factor from the node fold (may read high)
    skin_max_borrowed: Optional[str] = None   # donor material (SKIN_MAX_BORROWED)

    @property
    def total_rel_err(self) -> Optional[float]:
        """Headline +/-: kernel MC error (+) spectrum-fit uncertainty in quadrature."""
        return headline_rel_err(self.rel_err, self.spectrum_uncert)

    @property
    def bfo_total_rel_err(self) -> Optional[float]:
        return headline_rel_err(self.bfo_rel_err, self.bfo_spectrum_uncert)

    @property
    def skin_total_rel_err(self) -> Optional[float]:
        return headline_rel_err(self.skin_rel_err, self.skin_spectrum_uncert)

    @property
    def spectrum_extrapolated(self) -> bool:
        """True when >= SPE_EXTRAPOLATED_FRACTION of the headline dose comes from
        protons below the K2021 fit range: the spectrum part of the +/- is then a
        floor, not a 1-sigma (the extrapolated part has no quoted error)."""
        return (self.below_fit_fraction or 0.0) >= SPE_EXTRAPOLATED_FRACTION

    @property
    def validity_note(self) -> str:
        """Why the verdict is withheld (outside the depth grid) or only indicative
        (non-Al-equivalent wall); '' when neither applies."""
        notes = []
        if not self.calibrated:
            ad, top = self.areal_gcm2, self.kernel_max_gcm2
            if ad is None or top is None:
                notes.append("design is outside the SPE kernel's depth range")
            else:
                notes.append(
                    f"wall {ad:.0f} g/cm² is thicker than the SPE kernel's deepest "
                    f"{top:.0f} g/cm²; the number is the {top:.0f} g/cm² fold, which "
                    "overstates the dose of this thicker wall")
        if self.material_indicative:
            notes.append("wall is mostly hydrogen-rich or high-Z material, folded on "
                         "the aluminium kernel, so the dose is indicative only")
        return "; ".join(notes)

    @property
    def sky_label(self) -> str:
        if self.orbit:
            return (f"orbit, event from the whole open sky "
                    f"(sky fraction {self.sky_fraction:.4g})")
        if self.sky_fraction >= 1.0:
            return "beamed event, upper bound (sky fraction 1.0)"
        if self.sky_fraction == 0.5:
            return "isotropic event, Moon blocks 2π (sky fraction 0.5)"
        return f"sky fraction {self.sky_fraction:g}"

    @property
    def horizon_label(self) -> str:
        """How the site horizon entered the fold; '' on the open plain."""
        if not self.horizon_deg:
            return ""
        h = f"{self.horizon_deg:g}° horizon"
        if self.horizon_mode == "masked":
            return f"{h}: open sky ×{self.horizon_factor:.3f} (1 − sin α, dome)"
        if self.horizon_mode.startswith("not credited"):
            return (f"{h}: not credited for this shape (×1, conservative; the "
                    "shell kernel cannot model the longer low-elevation paths)")
        return f"{h}: {self.horizon_mode}, ×1"

    @property
    def event_mgy(self) -> float:
        return self.event_dose_gy * 1.0e3

    @property
    def event_msv(self) -> float:
        return self.event_dose_gy * self.quality_factor * 1.0e3

    @property
    def bfo_mgy_eq(self) -> Optional[float]:
        """Blood-forming-organ dose in mGy-Eq (RBE 1.5 x absorbed, 3-6 cm shell) --
        the binding acute constraint (NASA-STD-3001 30-day BFO limit 250 mGy-Eq)."""
        if self.bfo_dose_gy is None:
            return None
        return self.bfo_dose_gy * self.bfo_rbe * 1.0e3

    @property
    def effective_msv(self) -> Optional[float]:
        """NASA-Q effective dose of the event [mSv] (organ-shell weighted)."""
        return None if self.effective_dose_sv is None else self.effective_dose_sv * 1.0e3

    @property
    def deep_msv(self) -> Optional[float]:
        """Legacy 6-11 cm shell NASA-Q dose equivalent (pre-2026-12-08 'BFO')."""
        return None if self.deep_dose_eq_sv is None else self.deep_dose_eq_sv * 1.0e3

    @property
    def unit(self) -> str:
        """Unit of event_msv / the limit: mGy-Eq for the BFO headline, else mSv."""
        return "mGy-Eq" if self.headline == "bfo" else "mSv"

    @property
    def skin_mgy_eq(self) -> Optional[float]:
        """Skin dose in mGy-Eq (RBE 1.5 x absorbed, 0-0.5 cm shell, body-averaged) --
        the quantity NASA's 30-day skin limit (1500 mGy-Eq) is written in."""
        if self.skin_dose_gy is None:
            return None
        return self.skin_dose_gy * self.bfo_rbe * 1.0e3

    @property
    def skin_rbe_rel_err(self) -> Optional[float]:
        """MC error of skin_mgy_eq (the skin shell's absorbed-dose error)."""
        return self.skin_rel_err

    @property
    def skin_max_mgy_eq(self) -> Optional[float]:
        """Most-exposed skin in mGy-Eq: the upward-facing basal layer (50-100 um,
        0-30 deg zenith cap) = skin_mgy_eq x the measured factor. None where the
        factor was not measured."""
        if self.skin_mgy_eq is None or self.skin_max_factor is None:
            return None
        return self.skin_mgy_eq * self.skin_max_factor

    @property
    def skin_max_rel_err(self) -> Optional[float]:
        """MC error of skin_max_mgy_eq: skin shell (+) factor jackknife."""
        if self.skin_max_factor is None:
            return None
        return math.hypot(self.skin_rel_err or 0.0, self.skin_max_factor_rel_err or 0.0)

    @property
    def skin_max_spectrum_uncert(self) -> Optional[float]:
        return self.skin_rbe_spectrum_uncert

    @property
    def skin_max_below_fit_fraction(self) -> Optional[float]:
        return self.skin_rbe_below_fit_fraction

    @property
    def skin_max_lower_bound_reasons(self) -> list:
        """Why skin_max_mgy_eq is a lower bound ([] when it is a central value)."""
        if self.skin_max_factor is None:
            return []
        r = []
        if (self.skin_rbe_below_fit_fraction or 0.0) >= SPE_EXTRAPOLATED_FRACTION:
            r.append("soft protons reach the skin; the kernel stops at 10 MeV, and "
                     "protons below that would add to the 50–100 µm layer")
        if (self.horizon_deg or 0.0) > 0.0:
            r.append("the factor was measured under an open sky; a horizon removes "
                     "low-elevation dose from the average more than from the top")
        if self.orbit:
            r.append("in orbit the event arrives from the whole sky, so no side of the "
                     "body is favoured; the most-exposed value is the body average, "
                     "and the small extra for the 50–100 µm basal layer (up to ~1.2× "
                     "behind Al walls of 5 g/cm² or more, more behind thin walls) "
                     "has not been measured for a full sky")
        return r

    @property
    def skin_max_lower_bound(self) -> bool:
        return bool(self.skin_max_lower_bound_reasons)

    @property
    def skin_limit_mgy_eq(self) -> Optional[float]:
        """The skin value the 1500 mGy-Eq limit is judged on: most-exposed where
        measured, else the body average."""
        v = self.skin_max_mgy_eq
        return self.skin_mgy_eq if v is None else v

    def skin_fraction_of_limit(self) -> Optional[float]:
        """skin_limit_mgy_eq / the 1500 mGy-Eq 30-day skin limit."""
        v = self.skin_limit_mgy_eq
        return None if v is None else v / DOSE_LIMITS_MSV["nasa_30day_skin"]

    def skin_avg_fraction_of_limit(self) -> Optional[float]:
        """Body-averaged skin_mgy_eq / the 1500 mGy-Eq limit (reference)."""
        v = self.skin_mgy_eq
        return None if v is None else v / DOSE_LIMITS_MSV["nasa_30day_skin"]

    @property
    def skin_msv(self) -> Optional[float]:
        """Skin NASA-Q dose-equivalent [mSv] (reference; the skin LIMIT is judged on
        skin_mgy_eq)."""
        if self.skin_dose_gy is None or self.skin_quality_factor is None:
            return None
        return self.skin_dose_gy * self.skin_quality_factor * 1.0e3

    def fraction_of(self, limit_key: str = "nasa_30day") -> float:
        return self.event_msv / DOSE_LIMITS_MSV[limit_key]

    def verdict(self, limit_key: str = "nasa_30day") -> str:
        # Beyond the kernel's deepest depth the number is a clamped reference fold,
        # not a measurement of THIS design, so no verdict is issued.
        if not self.calibrated:
            return "NOT ASSESSED"
        f = self.fraction_of(limit_key)
        if f < 0.5:
            return "SAFE"
        if f < 1.0:
            return "MARGINAL"
        return "EXCEEDS LIMIT"

    def summary(self, limit_key: str = "nasa_30day") -> dict:
        return {
            "scenario": self.scenario_name,
            "rel_err": None if self.rel_err is None else round(self.rel_err, 3),
            "calibrated": self.calibrated,
            "material_indicative": self.material_indicative,
            "sky_fraction": self.sky_fraction,
            "horizon_deg": self.horizon_deg,
            "orbit": self.orbit,
            "horizon_factor": round(self.horizon_factor, 4),
            "validity_note": self.validity_note,
            "event_mGy": round(self.event_mgy, 2),
            "event_mSv": round(self.event_msv, 1),
            "unit": self.unit,
            "effective_mSv": (None if self.effective_msv is None
                              else round(self.effective_msv, 1)),
            "quality_factor": round(self.quality_factor, 2),
            "event_fluence_cm2": self.event_fluence_cm2,
            "spectrum": self.spectrum,
            "limit_mSv": DOSE_LIMITS_MSV[limit_key],
            "fraction_of_limit": round(self.fraction_of(limit_key), 3),
            "verdict": self.verdict(limit_key),
        }


def assess_spe(result: RunResult, scenario: SPEScenario,
               quality_factor: float = DEFAULT_SPE_QUALITY_FACTOR,
               skin: bool = True) -> Optional[SPEAssessment]:
    """Convert an SPE scenario into a total-event dose assessment by kernel fold.

    Behind shielding a direct phantom MC of an SPE is rare-tail-starved, so the dose
    is taken from folding the event's proton spectrum against the depth-resolved
    response kernel R(E) at the design's areal density (see fold_spe /
    [[thin-shield-bragg-limit]]). Transport, depth structure and per-organ NASA/ICRP
    quality factors are baked into R(E), so no per-event reruns are needed.

    `result` supplies only the design geometry (result.spec); its SPE MC dose is not
    used. skin=True makes the headline the SKIN shell; the deep blood-forming-organ
    dose -- the binding acute constraint -- is always populated (bfo_mgy_eq). With
    skin=False the headline IS that BFO number: event_dose_gy = the 3-6 cm shell's
    absorbed dose, quality_factor = the RBE 1.5, so event_msv is in mGy-Eq. The
    scenario's sky_fraction (0.5 isotropic default, 1.0 beamed upper bound) scales
    every dose linearly. Returns None only if the geometry is missing."""
    spec = getattr(result, "spec", None)
    if spec is None:
        return None

    fold = fold_spe(scenario, spec)
    shells = fold["shells"]
    sd, sd_sem = shells["skin"]["D"]
    sn, _ = shells["skin"]["N"]         # NASA/Cucinotta dose-equivalent
    bd, bd_sem = shells[SPE_BFO_SHELL]["D"]
    dn, _ = shells["deep"]["N"]
    organs = _load_spe_depth_kernel(fold["kernel_material"])["meta"]["organs"]
    e_n = sum(w * shells[sh]["N"][0] for sh, w in organs)
    # The shells are scored in the same histories, so their errors are positively
    # correlated and quadrature would understate the sum: add them linearly (the
    # full-correlation bound).
    e_sem = sum(w * shells[sh]["N"][1] for sh, w in organs)

    # headline: skin (NASA-Q dose equivalent, mSv) or BFO (RBE x absorbed, mGy-Eq);
    # both are always populated so the caller can show skin and BFO side by side.
    du, bl = fold["spectrum_uncert_shells"], fold["below_fit_shells"]
    pick = (lambda tab, sh, q: (tab[sh][q] if tab else None))
    if skin:
        hd, hd_sem, eff_q = sd, sd_sem, ((sn / sd) if sd else quality_factor)
        h_su, h_sb = pick(du, "skin", "N"), pick(bl, "skin", "N")
    else:
        hd, hd_sem, eff_q = bd, bd_sem, SPE_BFO_RBE
        h_su, h_sb = pick(du, SPE_BFO_SHELL, "D"), pick(bl, SPE_BFO_SHELL, "D")
    rel_err = (hd_sem / hd) if hd else None
    smx = skin_max_factor(fold["depth_gcm2"], getattr(scenario, "event", "") or "",
                          fold["kernel_material"], fold["spectrum"])
    if smx and fold.get("orbit", False):
        # SKIN_MAX_FACTOR = (0-30 deg zenith-cap basal layer) / (body average) under
        # the surface's upper-hemisphere sky: mostly an ANGULAR ratio, plus a small
        # basal-vs-averaged DEPTH ratio (~1.0-1.2 for Al >= 5 g/cm2). An isotropic
        # 4pi sky on the spherically symmetric kernel removes the angular part, so
        # the surface factor would over-read ~1.5-2.6x. The depth-only ratio is not
        # measured for a full sky: show the body average as a lower bound (x1, "orbit").
        smx = {"factor": 1.0, "rel_err": 0.0, "held": "orbit", "node_fold": False}

    return SPEAssessment(
        event_dose_gy=hd,
        quality_factor=eff_q,
        event_fluence_cm2=fold["anchor_cm2"],
        sim_fluence_cm2=fold["folded_cm2"],
        scenario_name=scenario.name,
        rel_err=rel_err,
        event=getattr(scenario, "event", "") or "",
        method="kernel-fold",
        calibrated=fold["in_grid"],
        bfo_dose_gy=bd,
        bfo_rbe=SPE_BFO_RBE,
        effective_dose_sv=e_n,
        effective_rel_err=(e_sem / e_n) if e_n else None,
        deep_dose_eq_sv=dn,
        headline="skin" if skin else "bfo",
        skin_dose_gy=sd,
        skin_quality_factor=(sn / sd) if sd else None,
        skin_rel_err=(sd_sem / sd) if sd else None,
        areal_gcm2=fold["areal_gcm2"],
        kernel_wall_gcm2=fold["depth_gcm2"],
        kernel_max_gcm2=fold["kernel_max_gcm2"],
        kernel_material=fold["kernel_material"],
        sky_fraction=fold["sky_fraction"],
        horizon_deg=fold["horizon_deg"],
        orbit=fold.get("orbit", False),
        horizon_factor=fold["horizon_factor"],
        horizon_mode=fold["horizon_mode"],
        material_indicative=_spe_material_indicative(spec),
        spectrum=fold["spectrum"],
        spectrum_label=fold["spectrum_label"],
        spectrum_uncert=h_su,
        bfo_spectrum_uncert=pick(du, SPE_BFO_SHELL, "D"),
        skin_spectrum_uncert=pick(du, "skin", "N"),
        below_fit_fraction=h_sb,
        bfo_below_fit_fraction=pick(bl, SPE_BFO_SHELL, "D"),
        skin_below_fit_fraction=pick(bl, "skin", "N"),
        bfo_rel_err=(bd_sem / bd) if bd else None,
        skin_rbe_spectrum_uncert=pick(du, "skin", "D"),
        skin_rbe_below_fit_fraction=pick(bl, "skin", "D"),
        skin_max_factor=smx["factor"] if smx else None,
        skin_max_factor_rel_err=smx["rel_err"] if smx else None,
        skin_max_held=smx["held"] if smx else None,
        skin_max_node_fold=bool(smx and smx.get("node_fold")),
        skin_max_borrowed=(smx or {}).get("borrowed"),
    )


if __name__ == "__main__":
    print(f"GCR composition fluxes (phi=400 MV), /cm2/s:")
    tot = 0.0
    for name, particle, z, a, ab, group in GCR_COMPOSITION:
        f = gcr_species_fluence_rate(z, a, ab, 400.0)
        tot += f
        print(f"  {name:3s} ({particle:16s}) abundance={ab:<7g} flux={f:8.3f}  [{group}]")
    print(f"  total scalar fluence rate: {tot:.3f} /cm2/s")
    # sanity: integral GCR proton flux at solar min is a few /cm2/s
