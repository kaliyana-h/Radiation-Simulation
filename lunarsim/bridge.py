"""TOPAS bridge: HabitatSpec -> runnable parameter file -> executed run -> results.

This is the "connected directly to TOPAS" layer. Given a HabitatSpec and a run
tier (how many primaries), it:
  1. lays out an isolated run directory,
  2. generates the GCR source include at the requested statistics (make_source.py),
  3. copies the shared lunar_environment.txt (regolith + materials) in,
  4. writes a complete, self-contained habitat .txt (header + physics + World +
     generated geometry + scorers + the two includes),
  5. runs the topas binary headless under that directory,
  6. parses the fluence/dose scorer CSVs into a RunResult.

Everything CWD-relative (TOPAS resolves includeFile against the working dir), so
each run is hermetic and many can execute in parallel from their own dirs.
"""
from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .spec import HabitatSpec, regolith_layer_materials
from .geometry import (build_geometry, build_scorers, _outer_gauge_radius,
                       _enclosing_radius_cm, SI_LET_NBINS)

# ----------------------------------------------------------------------
# Environment / install locations (override via env vars for other hosts)
# ----------------------------------------------------------------------
TOPAS_ROOT = Path(os.environ.get("TOPAS_ROOT", Path.home() / "topas"))
TOPAS_BIN = Path(os.environ.get("TOPAS_BIN", TOPAS_ROOT / "bin" / "topas"))
G4_DATA_DIR = Path(os.environ.get("TOPAS_G4_DATA_DIR", Path.home() / "G4Data"))
MAKE_SOURCE = TOPAS_ROOT / "make_source.py"
ENV_INCLUDE = TOPAS_ROOT / "lunar_environment.txt"

PHYSICS = "FTFP_BERT_HP"          # REDMoon neutron transport (see lunar_environment.txt)


def _scoring_threads() -> int:
    """TOPAS worker-thread count for a scoring run, from $LUNARSIM_THREADS.

    TOPAS `i:Ts/NumberOfThreads` semantics (verified from this build's banner):
    0 = ALL available cores (auto-detected -- 24 on the PC), a positive N =
    exactly N threads, a negative -n = (machine cores - n). So the default 0
    already uses the whole box; set LUNARSIM_THREADS=-2 to leave two cores free
    for the OS and the Dash server, keeping the GUI responsive while a run
    saturates the rest. The physics is unchanged either way: TOPAS seeds
    per-event, so the dose is bit-identical across thread counts (proven by
    scripts/threads_ab.py), and the custom scorers accumulate per-instance via
    AccumulateHit and are merged by TOPAS across threads. Negative values are
    intentional and must NOT be clamped to >= 0."""
    try:
        return int(os.environ.get("LUNARSIM_THREADS", "0"))
    except ValueError:
        return 0

# ----------------------------------------------------------------------
# Source-dome sizing
# ----------------------------------------------------------------------
DEFAULT_BEAM_RADIUS_CM = 1400.0   # sky-dome source distance for the calibrated envelope
DEFAULT_BEAM_SPOT_CM = 900.0      # per-source disc radius (illuminated footprint)
# BeamRadius must clear the outer fluence gauge: each GCR source is a *parallel*
# beam launched from distance BeamRadius and fired inward, so a gauge point P is
# illuminated only when BeamRadius > P.n_hat.  Since P.n_hat <= |P| <= rg, keeping
# BeamRadius > rg guarantees every gauge point stays downstream of every source
# disc; otherwise fluence_outside re-collapses and the dose inflates (the tall/
# thick-cylinder corner found in the geometry audit).  150 cm keeps the whole
# currently-validated envelope (max gauge rg ~= 1200) at exactly 1400 and only
# grows designs whose gauge would otherwise approach or exceed the source plane.
_BEAM_RADIUS_MARGIN_CM = 150.0


def beam_radius_for(spec: HabitatSpec) -> float:
    """Source-dome distance for this design's run.

    Returns the default 1400 cm for every design inside the calibrated envelope
    (outer gauge rg <= 1200 cm) and only grows it for very large enclosures whose
    gauge would otherwise poke past the source plane.  Safe to vary per design:
    the GCR sources are parallel beams through a Vacuum World, so the field at the
    habitat, and hence D / fluence_outside, is invariant to BeamRadius, 
    meaning no CAL re-anchor is needed.  gauge_corr in
    dosimetry restores fluence_outside to the fixed 800 cm reference independently."""
    return max(DEFAULT_BEAM_RADIUS_CM,
               _outer_gauge_radius(spec) + _BEAM_RADIUS_MARGIN_CM)


# ----------------------------------------------------------------------
# Run configuration
# ----------------------------------------------------------------------
@dataclass
class RunTier:
    """How much statistics to throw at a design. total primaries =
    rings * azimuth * histories_per_source."""
    name: str
    rings: int
    azimuth: int
    histories: int           # per source
    phi_mv: float = 400.0    # solar-minimum modulation (worst case)
    # GCR horizon mask (deg elevation; 0 = open flat plain, the validated default).
    # Carried on the tier so the source (make_source --horizon) and the flood
    # normalisation (dosimetry.sky_open_fraction) can never disagree.
    horizon_deg: float = 0.0
    # Orbit scenario (2026-12-15, opt-in; False = lunar surface, the validated
    # default and byte-identical run). True = free-flying closed spherical module:
    # 4 pi GCR sky (make_source --sky full) minus a Moon cone of `moon_block` x 4 pi
    # about nadir, no regolith in the world, dome shape only. The flood
    # normalisation multiplies by 2(1 - moon_block) (dosimetry.sky_open_fraction).
    orbit: bool = False
    moon_block: float = 0.0

    @property
    def total_primaries(self) -> int:
        return self.rings * self.azimuth * self.histories


QUICK_LOOK = RunTier("quick", rings=5, azimuth=8, histories=25)     # ~1e3, ~minutes
FULL_RUN = RunTier("full", rings=6, azimuth=12, histories=140)      # ~1e4
# Deliberately tiny: a viewer wants a legible cascade, not 1e3 overlapping tracks.
VIS_TIER = RunTier("vis", rings=5, azimuth=8, histories=2)          # ~80 primaries
TIERS = {"quick": QUICK_LOOK, "full": FULL_RUN}


# ----------------------------------------------------------------------
# Solar Particle Event scenario
# ----------------------------------------------------------------------
# A GCR run is a *chronic* field scored as a dose RATE over a mission. An SPE is
# a *single acute event*: a fixed total proton fluence (protons/cm^2, integrated
# over the whole event) arriving as a beam/cone from the Sun. So an SPE has no
# per-second flux, it is normalised to a total event fluence and scored against
# the acute 30-day BFO limit, not an annual rate. This dataclass carries both the
# source-shape parameters (fed to make_source --mode spe) and the real event
# fluence used by dosimetry.assess_spe to set the absolute scale.
@dataclass(frozen=True)
class SPEScenario:
    name: str
    event: str               # named solar-max design event in make_source.SPE_EVENTS
    fluence_cm2: float       # free-space event proton fluence over the sampled
                             #   10 MeV-20 GeV band, /cm^2 (K2021 fit; display only,
                             #   dosimetry.fold_spe integrates the spectrum itself)
    zenith_deg: float = 45.0     # Sun elevation: look-direction from zenith
    azimuth_deg: float = 0.0
    cone_deg: float = 25.0       # angular half-spread of the arriving beam
    r0_MV: Optional[float] = None   # LEGACY King rigidity; set -> King spectrum
    e0_MeV: Optional[float] = None  # LEGACY: exp-in-energy spectrum instead of rigidity
    # Spectrum model: "k2021" = Koldobskiy et al. 2021 GLE Band fit (shipped
    # default since 2026-11-29); "king" = legacy King exp-in-rigidity (pre-11-29).
    spectrum: str = "k2021"
    # Fraction of the free-space omnidirectional event fluence that reaches the
    # habitat (dosimetry.fold_spe). 0.5 = isotropic event, the Moon blocks the lower
    # 2 pi (HZETRN/OLTARIS lunar-surface convention, same as the GCR upper
    # hemisphere). 1.0 = the whole event fluence arrives from the sky: a beamed /
    # strongly anisotropic event, the upper bound. The K2021 fluences are
    # free-space omnidirectional event integrals (Koldobskiy et al. 2021,
    # A&A 647, A132), so the sky fraction applies to them directly.
    sky_fraction: float = 0.5
    # Site horizon (deg elevation; 0 = open flat plain). Applied in the fold by
    # dosimetry.spe_horizon_factor, not in the MC source (the SPE cone never
    # reaches below the Sun's 45 deg elevation).
    horizon_deg: float = 0.0
    # Free-flying orbit (CANDIDATE): no Moon below, so an isotropic event reaches
    # the module from 4pi(1 - f); set via dosimetry.spe_orbit_scenario, which puts
    # sky_fraction = 1 - moon_block and clears the horizon.
    orbit: bool = False


# The physically-worst SPE differs by shielding regime (a genuine physics fork).
# The SPE spectra are the Koldobskiy et al. 2021 (A&A 647, A132) modified Band
# fits to each event's GLEs (make_source.k2021_*); fluence_cm2 is that fit
# integrated over the source's sampled 10 MeV-20 GeV band (display only).
#
#   Behind the thick 147 g/cm^2 regolith wall the crew see, protons below ~420 MeV
#   are stopped, so residual deep-organ/BFO dose is driven by the HARD tail. Feb-1956
#   (GLE 5) is the hardest modern event: with ~13x LESS total fluence than Aug-1972,
#   its fluence above 430 MeV is ~18x higher, so it is the most dangerous event
#   *inside* the shielded habitat -- the design worst case.
WORST_CASE_SPE = SPEScenario(
    name="Worst-case SPE inside shield (Feb-1956 / GLE 5, hard)",
    event="feb1956", fluence_cm2=3.091e9, zenith_deg=45.0, cone_deg=25.0)

# Soft, extreme-fluence Aug-1972-class event (GLE 24+25): worst for SKIN / thin
# shielding / acute surface risk, but its soft protons are largely stopped by thick
# regolith. Kept for the crossover comparison (higher skin dose, lower deep dose
# than Feb-1956).
SOFT_SPE = SPEScenario(
    name="Soft high-fluence SPE (Aug-1972 class)",
    event="aug1972", fluence_cm2=3.945e10, zenith_deg=45.0, cone_deg=25.0)

# Intermediate Oct-1989 GLE-series event (GLE 43+44+45): harder than Aug-1972 but
# softer than Feb-1956, at large fluence. Lies between SOFT_SPE and WORST_CASE_SPE
# in deep dose, so it fills the design envelope the other two bracket.
OCT1989_SPE = SPEScenario(
    name="Hard-intermediate SPE (Oct-1989 GLE series)",
    event="oct1989", fluence_cm2=3.699e9, zenith_deg=45.0, cone_deg=25.0)


# Viewer blocks. ParticleType colouring separates the penetrating secondary
# neutrons (green) from the red primary/knock-on protons. Appended only when a
# viewer is requested; headless batch runs never include any of this.
#
# Modes:
#   "qt"     live OpenGL window via Qt        (UseQt=true)  -- richest, but on
#            some WSL GL stacks Qt segfaults during context creation.
#   "oglx"   live OpenGL window via raw GLX   (UseQt=false) -- different code
#            path, often survives where Qt does not.
#   "vrml"   NO live window: writes g4_*.wrl  -- runs fully headless (the proven
#            path), open the file in a Windows 3D viewer. Guaranteed to render.

# Shared trajectory colouring + soft-hash cut (valid for every mode).
_COLOR_LINES = """iv:Gr/Color/cyan    = 4 0   230 230 255
iv:Gr/Color/magenta = 4 255 0   230 255
iv:Gr/Color/white   = 4 255 255 255 255
d:Gr/OnlyIncludeParticlesWithInitialKEAbove = 10. MeV
s:Gr/MyView/ColorBy                    = "ParticleType"
sv:Gr/MyView/ColorByParticleTypeNames  = 8 "proton" "neutron" "gamma" "e-" "e+" "pi+" "pi-" "alpha"
sv:Gr/MyView/ColorByParticleTypeColors = 8 "red" "green" "yellow" "cyan" "magenta" "white" "white" "blue\""""

_OPENGL_BLOCK = f"""
# ---- live OpenGL window (camera lifted from lunar_habitat.txt) ----
s:Gr/MyView/Type                = "OpenGL"
uv:Gr/MyView/UpVector           = 3 0.0 0.0 1.0
d:Gr/MyView/Theta               = 78.0 deg
d:Gr/MyView/Phi                 = 0.0 deg
s:Gr/MyView/Projection          = "Perspective"
d:Gr/MyView/PerspectiveAngle    = 30.0 deg
u:Gr/MyView/Zoom                = 0.40
b:Gr/MyView/IncludeAxes         = "false"
b:Gr/MyView/IncludeTrajectories = "true"
b:Gr/MyView/IncludeStepPoints   = "false"
i:Gr/MyView/TrajectoryLineWidth = 2
i:Gr/MyView/WindowSizeX         = 1600
i:Gr/MyView/WindowSizeY         = 1100

{_COLOR_LINES}
"""

# Headless file output: geometry + trajectories with colour, no GL context.
# View the .heprep in HepRApp (Java) or jas3
_HEPREP_BLOCK = f"""
# ---- HepRep file output (headless; view the .heprep in HepRApp/jas3) ----
s:Gr/MyView/Type                = "HepRepFile"
b:Gr/MyView/IncludeAxes         = "false"
b:Gr/MyView/IncludeTrajectories = "true"
b:Gr/MyView/IncludeStepPoints   = "false"

{_COLOR_LINES}
"""

# Headless CPU ray-trace to a JPEG: geometry only (NO trajectories), but zero
# external viewer. Camera from lunar_habitat.txt
_RAYTRACER_BLOCK = """
# ---- RayTracer JPEG output (headless; geometry only, no particle tracks) ----
s:Gr/MyView/Type             = "RayTracer"
uv:Gr/MyView/UpVector        = 3 0.0 0.0 1.0
d:Gr/MyView/Theta            = 78.0 deg
d:Gr/MyView/Phi              = 0.0 deg
u:Gr/MyView/Zoom             = 0.40
i:Gr/MyView/WindowSizeX      = 1200
i:Gr/MyView/WindowSizeY      = 900
b:Gr/MyView/IncludeAxes      = "false"
"""


def _viewer_block(mode: str) -> str:
    if mode in ("qt", "oglx"):
        return _OPENGL_BLOCK
    if mode == "heprep":
        return _HEPREP_BLOCK
    if mode == "raytracer":
        return _RAYTRACER_BLOCK
    return ""


@dataclass(frozen=True)
class SourceBias:
    """Unbiased position importance sampling of the GCR discs toward the crew
    phantom (WeightedDiscBeam extension; needs the extension build).

    A `fraction` of each disc's histories start inside the phantom's shadow
    circle of radius phantom_radius_cm + margin_cm; every primary carries the
    weight p_true/q, so all weight-honouring scorers keep the physical field.
    Uses only the phantom's position and size -- target-blind. Off by default."""
    fraction: float = 0.5
    margin_cm: float = 40.0

    def for_spec(self, spec: HabitatSpec) -> tuple:
        """(target_z_cm, radius_cm, fraction) for make_source --bias-*."""
        return (float(spec.crew_height_cm),
                float(spec.phantom_radius_cm) + float(self.margin_cm),
                float(self.fraction))


@dataclass
class RunResult:
    spec: HabitatSpec
    tier: RunTier
    run_dir: Path
    returncode: int
    wall_seconds: float
    dose_gy: Optional[float] = None              # central crew phantom (point dose)
    phantom_doseeq_sv: Optional[float] = None    # central crew phantom, LET-weighted (ICRP-60 Q)
    phantom_doseeq_nasa_sv: Optional[float] = None  # same phantom, NASA/Cucinotta Q twin
    skin_dose_gy: Optional[float] = None         # inner-wall lining (habitat-wide dose)
    skin_doseeq_sv: Optional[float] = None       # inner-wall lining, LET-weighted (ICRP-60 Q)
    skin_doseeq_nasa_sv: Optional[float] = None  # same lining, NASA/Cucinotta Q twin
    neutron_doseeq_fraction: Optional[float] = None  # H_neutron / H_total on the skin lining
    neutral_dose_fraction: Optional[float] = None    # D_neutral-entry / D_total, skin (LND-style split)
    neutron_abs_fraction: Optional[float] = None     # D_neutron-entry / D_total, skin
    si_to_skin_ratio: Optional[float] = None          # D_Si / D_skin (thin Si detector, harness-only)
    si_charged_to_skin_ratio: Optional[float] = None  # D_Si,charged-entry / D_skin
    si_neutral_to_skin_ratio: Optional[float] = None  # D_Si,neutral-entry / D_skin
    si_neutron_to_skin_ratio: Optional[float] = None  # D_Si,neutron-entry / D_skin
    si_gamma_to_skin_ratio: Optional[float] = None    # D_Si,gamma-entry / D_skin
    si_doseeq_charged_to_skin_ratio: Optional[float] = None  # H_Si,charged (ICRP-60 Q) / D_skin
    si_charged_let_ratios: Optional[tuple] = None     # per water-LET bin D_Si,charged / D_skin
    fluence_inside: Optional[float] = None
    fluence_outside: Optional[float] = None
    log_tail: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.dose_gy is not None

    @property
    def transmission(self) -> Optional[float]:
        """Fraction of fluence that penetrated the wall (lower is better)."""
        if self.fluence_inside is None or not self.fluence_outside:
            return None
        return self.fluence_inside / self.fluence_outside


# ----------------------------------------------------------------------
# Parameter-file assembly
# ----------------------------------------------------------------------
def _world_half_cm(spec: HabitatSpec, beam_radius_cm: float,
                   beam_spot_cm: float = 900.0) -> float:
    """World must contain the sky-dome source ring, the habitat, and the 3 m
    regolith column below. Margin to avoid clipping the outer source discs."""
    # a vertical cylinder reaches z = effective_height + wall at its roof; a
    # quonset reaches +/- (effective_height/2 + total_wall) along its axis once
    # the end-cap bulkheads are added, still bounded by the vertical term below,
    # but both can exceed the (radial) outer radius, so size to the largest extent.
    vertical = spec.effective_height_cm + spec.total_wall_cm
    # a source disc of radius beam_spot on the sky-dome (radius beam_radius) has its
    # farthest emission point at hypot(beam_radius, beam_spot) off-origin along an
    # axis (max of R.sin@ + S.cos@ over zenith angle @); the world must contain it,
    # else TOPAS clips the widest discs and silently under-fills the far sky.
    source_reach = (beam_radius_cm ** 2 + beam_spot_cm ** 2) ** 0.5
    # the buried block's regolith berm + overburden push its farthest corner well
    # past both outer_radius and `vertical`; _enclosing_radius_cm captures it.
    enclosing = _enclosing_radius_cm(spec)
    return max(source_reach, spec.outer_radius_cm, vertical, enclosing, 300.0) + 300.0


def build_parameter_file(spec: HabitatSpec, tier: RunTier,
                         source_include: str, env_include: str,
                         beam_radius_cm: float = 1400.0,
                         beam_spot_cm: float = 900.0,
                         threads: int = 0, seed: int = 1,
                         viewer: str = "", ion_z: int = 0, ion_a: int = 0) -> str:
    """Return the full text of a runnable TOPAS habitat file.

    viewer="" (default) is headless for batch. "qt"/"oglx" open a live OpenGL
    window (Qt vs raw GLX) with PauseBeforeQuit so it stays up. "vrml" stays
    headless but writes g4_*.wrl geometry+trajectory files to open elsewhere."""
    spec.validate()
    half = _world_half_cm(spec, beam_radius_cm, beam_spot_cm)
    live_window = viewer in ("qt", "oglx")
    pause = "true" if live_window else "false"
    use_qt = "true" if viewer == "qt" else "false"
    vis_block = _viewer_block(viewer)
    reg1, reg2, reg3 = regolith_layer_materials(spec.regolith_site)
    orbit = bool(getattr(tier, "orbit", False))
    if orbit:
        if getattr(tier, "horizon_deg", 0.0):
            raise ValueError("a horizon mask is a surface option; not in orbit")
        regolith_block = (f"# ORBIT: free-flying closed module, no lunar ground. The Moon "
                          f"blocks {tier.moon_block:.6g} of 4pi\n# (a nadir cone removed "
                          f"from the 4pi source); its albedo is not modelled.")
        env_comment = "# Materials only (regolith layers stripped for the orbit run)"
    else:
        regolith_block = f"""# Regolith site ({spec.regolith_site}): assign the three surface-layer Materials
# directly here. TOPAS 3.9 does NOT resolve string-to-string parameter links, so
# the environment include leaves RegolithL*/Material unset and we set it per-run.
# Must precede the include so these are the sole definition (any buried
# berm/overburden Material is set the same way inside build_geometry).
s:Ge/RegolithL1/Material = "{reg1}"
s:Ge/RegolithL2/Material = "{reg2}"
s:Ge/RegolithL3/Material = "{reg3}\""""
        env_comment = "# Lunar surface: regolith stack + realistic materials"
    return f"""# ============================================================
# Auto-generated lunar habitat run  --  design: {spec.safe_name}
#   shape={spec.shape}  inner_r={spec.inner_radius_cm:.1f} cm
#   walls={[ (w.material, w.thickness_cm) for w in spec.walls ]}
#   areal density={spec.areal_density_gcm2():.1f} g/cm2  tier={tier.name}
#   (generated by lunarsim.bridge -- do not hand-edit)
# ============================================================

i:Ts/Seed            = {seed}
i:Ts/NumberOfThreads = {threads}
b:Ts/PauseBeforeQuit = "{pause}"
b:Ts/UseQt           = "{use_qt}"

# Physics set absolutely so it overrides every include chain (see memory:
# lunar-environment-module -- duplicate-physics-chain gotcha).
s:Ph/Default/Type = "{PHYSICS}"

# World
s:Ge/World/Type      = "TsBox"
s:Ge/World/Material  = "Vacuum"
d:Ge/World/HLX       = {half:.1f} cm
d:Ge/World/HLY       = {half:.1f} cm
d:Ge/World/HLZ       = {half:.1f} cm
b:Ge/World/Invisible = "true"

{regolith_block}

{build_geometry(spec, orbit=orbit)}

{build_scorers(spec, ion_z, ion_a)}

{env_comment}
includeFile = {env_include}

# GCR primary source ({tier.total_primaries} primaries, phi={tier.phi_mv:.0f} MV)
includeFile = {source_include}
{vis_block}"""


def orbit_environment_text(text: str) -> str:
    """The environment include with the RegolithL1-3 ground blocks removed and
    every material definition kept (orbit runs have no lunar ground)."""
    import re
    pat = re.compile(r"^\s*\w+:Ge/RegolithL[123]/")
    kept = [ln for ln in text.splitlines(keepends=True) if not pat.match(ln)]
    left = [ln.strip() for ln in kept
            if re.match(r"^\s*\w+:Ge/", ln)]
    if left:  # a new ground/floor component would otherwise ride into orbit runs
        raise ValueError("orbit environment still has geometry lines after the "
                         f"RegolithL1-3 strip: {left[:3]}")
    return "# [orbit] RegolithL1-3 geometry stripped by lunarsim.bridge\n" + "".join(kept)


def write_environment(run_dir: Path, tier: RunTier) -> Path:
    """Place the environment include beside the run file (includeFile is
    CWD-relative): a verbatim copy on the surface, the regolith-free text in orbit."""
    dest = run_dir / "lunar_environment.txt"
    if getattr(tier, "orbit", False):
        dest.write_text(orbit_environment_text(ENV_INCLUDE.read_text()))
    else:
        shutil.copy(ENV_INCLUDE, dest)
    return dest


# ----------------------------------------------------------------------
# Source generation
# ----------------------------------------------------------------------
def generate_source(run_dir: Path, tier: RunTier,
                    beam_radius_cm: float = 1400.0,
                    beam_spot_cm: float = 900.0,
                    particle: str = "proton",
                    ion_z: int = 1, ion_a: int = 1,
                    spe: Optional[SPEScenario] = None,
                    strata: int = 1, stratum: int = 0,
                    bias: Optional[tuple] = None) -> Path:
    """Invoke make_source.py to write a source include into run_dir.

    Default (spe=None) writes a GCR source: particle/ion_z/ion_a select the GCR
    species (protons by default); the heavy-ion species are transported one per
    run and summed in dosimetry. When `spe` is given, writes a directional SPE
    cone source instead (protons only), firing the whole tier budget from the one
    solar look-direction so a single-source event matches a GCR batch in cost.

    make_source reads the GCR model from its env at import, so the subprocess gets
    the CALLING THREAD's model (dosimetry.current_model(), i.e. the enclosing
    use_model scope) explicitly rather than whatever os.environ holds -- the beam
    always matches the flux normalisation of the run that requested it.

    strata > 1 emits only energy band `stratum` of the GCR spectrum (the
    stratified flood, see jobs._run_composition); strata=1 is the full spectrum
    and the command line is unchanged.

    bias=(target_z_cm, radius_cm, fraction) switches the GCR discs to the
    weighted, phantom-biased WeightedDiscBeam source (SourceBias.for_spec);
    None (default) leaves the command line unchanged. GCR only."""
    from . import dosimetry          # local: dosimetry imports bridge
    env = dict(os.environ, **dosimetry.current_model().env())
    if spe is not None and bias is not None:
        raise ValueError("source bias applies to the GCR discs only, not an SPE cone")
    if spe is not None:
        out = run_dir / "spe_source.txt"
        cmd = [
            sys.executable, str(MAKE_SOURCE),
            "--mode", "spe",
            "--histories", str(tier.total_primaries),   # one cone -> full budget
            "--spe-zenith", str(spe.zenith_deg),
            "--spe-azimuth", str(spe.azimuth_deg),
            "--spe-cone", str(spe.cone_deg),
            "--spe-event", spe.event,
            "--beam-radius", str(beam_radius_cm),
            "--beam-spot", str(beam_spot_cm),
            "--out", str(out),
        ]
        cmd += ["--spe-spectrum", spe.spectrum]
        if spe.r0_MV is not None:            # LEGACY King with this rigidity
            cmd += ["--spe-r0", str(spe.r0_MV)]
        if spe.e0_MeV is not None:           # LEGACY exp-in-energy spectrum
            cmd += ["--spe-e0", str(spe.e0_MeV)]
        subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
        return out
    out = run_dir / "gcr_source.txt"
    cmd = [
        sys.executable, str(MAKE_SOURCE),
        "--mode", "gcr",
        "--rings", str(tier.rings),
        "--azimuth", str(tier.azimuth),
        "--histories", str(tier.histories),
        "--phi", str(tier.phi_mv),
        "--beam-radius", str(beam_radius_cm),
        "--beam-spot", str(beam_spot_cm),
        "--particle", particle,
        "--ion-z", str(ion_z),
        "--ion-a", str(ion_a),
        "--out", str(out),
    ]
    if strata > 1:
        cmd += ["--strata", str(strata), "--stratum", str(stratum)]
    if bias is not None:
        tz, rb, f = bias
        cmd += ["--bias-target-z", repr(float(tz)), "--bias-radius", repr(float(rb)),
                "--bias-fraction", repr(float(f))]
    if getattr(tier, "horizon_deg", 0.0):
        cmd += ["--horizon", repr(float(tier.horizon_deg))]
    if getattr(tier, "orbit", False):
        cmd += ["--sky", "full", "--moon-block", repr(float(tier.moon_block))]
    subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    return out


# ----------------------------------------------------------------------
# Scorer CSV parsing
# ----------------------------------------------------------------------
def _read_scalar_csv(path: Path) -> Optional[float]:
    """TOPAS writes a one-line summary CSV for a whole-volume scorer; the
    numeric value is the last comma-separated field on the first data row."""
    if not path.exists():
        return None
    with path.open() as fh:
        for row in csv.reader(fh):
            if not row or row[0].lstrip().startswith("#"):
                continue
            try:
                return float(row[-1])
            except ValueError:
                continue
    return None


def _pop_entry_channel_fractions(results: dict) -> None:
    """Turn the EntryChannelDose CSV values into fractions of the PRIMARY CrewSkin
    absorbed dose (same lining, same run, so normalisation cancels), in place.
    Must run before _fold_secondary_into_skin, like the neutron dose-eq fraction.
    Charged share = 1 - neutral_dose_fraction. None when either side is missing.
    The optional thin Si detector's doses (si_detector_um) ride the same path as
    ratios to the skin dose: absolute D_Si = skin dose x si_to_skin_ratio."""
    base = results.get("skin_dose_gy")
    for key, out in (("skin_dose_neutral_gy", "neutral_dose_fraction"),
                     ("skin_dose_neutron_abs_gy", "neutron_abs_fraction"),
                     ("si_dose_gy", "si_to_skin_ratio"),
                     ("si_dose_charged_gy", "si_charged_to_skin_ratio"),
                     ("si_dose_neutral_gy", "si_neutral_to_skin_ratio"),
                     ("si_dose_neutron_gy", "si_neutron_to_skin_ratio"),
                     ("si_dose_gamma_gy", "si_gamma_to_skin_ratio"),
                     ("si_doseeq_charged_sv", "si_doseeq_charged_to_skin_ratio")):
        part = results.pop(key, None)
        results[out] = part / base if (part is not None and base) else None
    # charged-channel LET spectrum: one ratio per SI_LET_EDGES_KEV_UM bin, or None
    # unless every bin's CSV was read (a partial spectrum would mis-normalise).
    bins = results.pop("si_let_charged_gy", None)
    results["si_charged_let_ratios"] = (
        tuple(b / base for b in bins)
        if (bins and base and all(b is not None for b in bins)) else None)


def parse_results(run_dir: Path) -> dict:
    return {
        "dose_gy": _read_scalar_csv(run_dir / "phantom_dose.csv"),
        "phantom_doseeq_sv": _read_scalar_csv(run_dir / "phantom_doseeq.csv"),
        "phantom_doseeq_nasa_sv": _read_scalar_csv(run_dir / "phantom_doseeq_nasa.csv"),
        "skin_dose_gy": _read_scalar_csv(run_dir / "skin_dose.csv"),
        "skin_doseeq_sv": _read_scalar_csv(run_dir / "skin_doseeq.csv"),
        "skin_doseeq_nasa_sv": _read_scalar_csv(run_dir / "skin_doseeq_nasa.csv"),
        # neutron-lineage twin of skin_doseeq (same CrewSkin lining); consumed into
        # neutron_doseeq_fraction below and popped before RunResult construction.
        "skin_doseeq_neutron_sv": _read_scalar_csv(run_dir / "skin_doseeq_neutron.csv"),
        # entry-channel absorbed-dose split of skin_dose (same lining); consumed
        # into neutral_dose_fraction / neutron_abs_fraction below and popped.
        "skin_dose_neutral_gy": _read_scalar_csv(run_dir / "skin_dose_neutral.csv"),
        "skin_dose_neutron_abs_gy": _read_scalar_csv(run_dir / "skin_dose_neutron_abs.csv"),
        # harness-only thin Si detector (absent unless LUNARSIM_SI_DETECTOR_UM);
        # consumed into si_*_to_skin_ratio below and popped.
        "si_dose_gy": _read_scalar_csv(run_dir / "si_dose.csv"),
        "si_dose_charged_gy": _read_scalar_csv(run_dir / "si_dose_charged.csv"),
        "si_dose_neutral_gy": _read_scalar_csv(run_dir / "si_dose_neutral.csv"),
        "si_dose_neutron_gy": _read_scalar_csv(run_dir / "si_dose_neutron.csv"),
        "si_dose_gamma_gy": _read_scalar_csv(run_dir / "si_dose_gamma.csv"),
        "si_doseeq_charged_sv": _read_scalar_csv(run_dir / "si_doseeq_charged.csv"),
        "si_let_charged_gy": [_read_scalar_csv(run_dir / f"si_let_charged_{k:02d}.csv")
                              for k in range(SI_LET_NBINS)],
        "fluence_inside": _read_scalar_csv(run_dir / "fluence_inside.csv"),
        "fluence_outside": _read_scalar_csv(run_dir / "fluence_outside.csv"),
        # Shape-specific secondary linings, folded into skin_* below and popped
        # before RunResult construction. All None for the dome, whose single
        # hemisphere shell already covers the whole crew envelope.
        #   cylinder -> roof_* (flat roof underside)
        #   quonset  -> capa_*/capb_* (the two flat end bulkheads)
        "roof_dose_gy": _read_scalar_csv(run_dir / "roof_dose.csv"),
        "roof_doseeq_sv": _read_scalar_csv(run_dir / "roof_doseeq.csv"),
        "roof_doseeq_nasa_sv": _read_scalar_csv(run_dir / "roof_doseeq_nasa.csv"),
        "capa_dose_gy": _read_scalar_csv(run_dir / "capa_dose.csv"),
        "capa_doseeq_sv": _read_scalar_csv(run_dir / "capa_doseeq.csv"),
        "capa_doseeq_nasa_sv": _read_scalar_csv(run_dir / "capa_doseeq_nasa.csv"),
        "capb_dose_gy": _read_scalar_csv(run_dir / "capb_dose.csv"),
        "capb_doseeq_sv": _read_scalar_csv(run_dir / "capb_doseeq.csv"),
        "capb_doseeq_nasa_sv": _read_scalar_csv(run_dir / "capb_doseeq_nasa.csv"),
    }


def _crewskin_volumes_cm3(spec: HabitatSpec) -> tuple[float, float]:
    """(barrel-lining, roof-disc) volumes of the cylinder crew-skin scorer, in cm^3.

    Both linings are 2 cm-thick water. TOPAS's DoseToMedium 'Sum' is total dose =
    deposited energy / scoring-volume mass, so a whole-envelope skin dose is the
    mass- (hence, same material, volume-) weighted mean of the two faces. Geometry
    mirrors _cylinder: barrel r=[inner-2, inner] over full height H; roof disc
    r=[0, inner-6] over 2 cm (the inner-6 outer radius clears the InnerShell fluence
    gauge -- keep it in lockstep with the CrewRoof block in _cylinder)."""
    inner = spec.inner_radius_cm
    H = spec.effective_height_cm
    t = 2.0
    v_barrel = math.pi * (inner ** 2 - (inner - t) ** 2) * H
    v_roof = math.pi * (inner - 6.0) ** 2 * t
    return v_barrel, v_roof


def _quonset_skin_volumes_cm3(spec: HabitatSpec) -> tuple[float, float]:
    """(arch-lining, single-end-cap-lining) volumes of the quonset crew-skin scorer.

    Same mass-weighting rationale as _crewskin_volumes_cm3. Geometry mirrors
    _quonset: the arch lining is a half-annulus r=[inner-2, inner] over the full
    tunnel length (2*HL = effective_height); each end cap is a half-disc r=[0,
    inner-6] (the inner-6 radius clears the InnerShell gauge) 2 cm thick. The two
    ends are identical in volume but scored separately, so the caller folds this
    single-cap volume in twice."""
    inner = spec.inner_radius_cm
    length = spec.effective_height_cm          # 2 * HL
    t = 2.0
    v_arch = 0.5 * math.pi * (inner ** 2 - (inner - t) ** 2) * length
    v_cap = 0.5 * math.pi * (inner - 6.0) ** 2 * t
    return v_arch, v_cap


def _mass_weight_into_skin(results: dict, primary_vol: float,
                           secondaries: list[tuple]) -> None:
    """Fold secondary lining doses into skin_dose_gy / skin_doseeq_sv in place.

    `secondaries` is a list of (dose_gy, doseeq_sv, doseeq_nasa_sv, volume_cm3).
    Because TOPAS's 'Sum' dose is deposited energy / scoring-volume mass, the
    whole-envelope average is the mass- (same material, so volume-) weighted mean:
        D_env = sum(D_i * V_i) / sum(V_i)
    over the primary (arch/barrel) plus every present secondary. DoseEquivalent
    combines identically since DE*m = sum(E_k*Q_k) is additive (holds for either
    Q model). Dose and each dose-equivalent are accumulated independently so a
    secondary missing one CSV (None) drops out of that quantity's weighting
    without corrupting the others."""
    vol_idx = 3
    for key, idx in (("skin_dose_gy", 0), ("skin_doseeq_sv", 1),
                     ("skin_doseeq_nasa_sv", 2)):
        base = results.get(key)
        if base is None:
            continue
        num = base * primary_vol
        den = primary_vol
        for sec in secondaries:
            val = sec[idx]
            if val is not None:
                num += val * sec[vol_idx]
                den += sec[vol_idx]
        results[key] = num / den


def _fold_secondary_into_skin(spec: HabitatSpec, results: dict) -> None:
    """Mass-weight a shape's secondary wall linings into the reported skin dose.

    The base CrewSkin scorer covers only part of each non-dome envelope (the
    cylinder's side wall, the quonset's curved arch); the reported skin_* must be
    the crew's whole-inner-surface average. Secondary keys are always popped so
    RunResult(**results) sees only its own fields; folding happens only for shapes
    that define, and actually produced CSVs for, a secondary lining."""
    roof_d = results.pop("roof_dose_gy", None)
    roof_de = results.pop("roof_doseeq_sv", None)
    roof_den = results.pop("roof_doseeq_nasa_sv", None)
    capa_d = results.pop("capa_dose_gy", None)
    capa_de = results.pop("capa_doseeq_sv", None)
    capa_den = results.pop("capa_doseeq_nasa_sv", None)
    capb_d = results.pop("capb_dose_gy", None)
    capb_de = results.pop("capb_doseeq_sv", None)
    capb_den = results.pop("capb_doseeq_nasa_sv", None)
    if spec.shape in ("cylinder", "buried"):
        # buried reuses the cylinder barrel + CrewRoof lining verbatim, so the same
        # (barrel, roof-disc) volume split and roof fold apply.
        v_wall, v_roof = _crewskin_volumes_cm3(spec)
        _mass_weight_into_skin(results, v_wall,
                               [(roof_d, roof_de, roof_den, v_roof)])
    elif spec.shape == "quonset":
        v_arch, v_cap = _quonset_skin_volumes_cm3(spec)
        _mass_weight_into_skin(results, v_arch,
                               [(capa_d, capa_de, capa_den, v_cap),
                                (capb_d, capb_de, capb_den, v_cap)])


# ----------------------------------------------------------------------
# Top-level driver
# ----------------------------------------------------------------------
def run_design(spec: HabitatSpec, tier: RunTier = QUICK_LOOK,
               run_dir: Optional[Path] = None, threads: Optional[int] = None,
               seed: int = 1, keep: bool = True,
               particle: str = "proton", ion_z: int = 1, ion_a: int = 1,
               spe: Optional[SPEScenario] = None,
               cancel_cb: Optional[Callable[[], bool]] = None,
               strata: int = 1, stratum: int = 0,
               source_bias: Optional[SourceBias] = None) -> RunResult:
    """Generate, run, and parse a single design end-to-end (blocking).

    particle/ion_z/ion_a pick the GCR species (default protons). Passing `spe`
    switches the source to a directional solar-particle-event cone (protons); the
    resulting RunResult is scored with dosimetry.assess_spe, not assess().

    threads=None (the default) reads the worker-thread count from $LUNARSIM_THREADS
    via _scoring_threads(); pass an explicit int to override (the vis path pins 1).

    cancel_cb() -> True asks for a prompt stop: the in-flight TOPAS process is
    terminated (then killed if it lingers) instead of the caller waiting for it
    to finish, and a not-ok RunResult is returned. Without it the run is an
    ordinary blocking subprocess. This is what makes the GUI's "Cancel run"
    button interrupt a heavy species mid-transport rather than only between
    species/batches.

    source_bias=SourceBias(...) runs the GCR discs as the weighted phantom-biased
    WeightedDiscBeam source (needs the extension build); None = plain Beam."""
    if threads is None:
        threads = _scoring_threads()
    spec.validate()
    if run_dir is None:
        run_dir = Path(tempfile.mkdtemp(prefix=f"lunarsim_{spec.safe_name}_"))
    run_dir.mkdir(parents=True, exist_ok=True)

    # env include must sit beside the run file (includeFile is CWD-relative)
    write_environment(run_dir, tier)
    # size the source dome to this design so the outer gauge never pokes past it
    beam_radius = beam_radius_for(spec)
    generate_source(run_dir, tier, beam_radius_cm=beam_radius, particle=particle,
                    ion_z=ion_z, ion_a=ion_a, spe=spe, strata=strata, stratum=stratum,
                    bias=None if source_bias is None else source_bias.for_spec(spec))
    source_include = "spe_source.txt" if spe is not None else "gcr_source.txt"

    param_file = run_dir / "run.txt"
    param_file.write_text(build_parameter_file(
        spec, tier, source_include=source_include,
        env_include="lunar_environment.txt", beam_radius_cm=beam_radius,
        threads=threads, seed=seed, ion_z=ion_z, ion_a=ion_a))

    env = dict(os.environ, TOPAS_G4_DATA_DIR=str(G4_DATA_DIR))
    t0 = time.time()
    # Popen + poll (not the simpler blocking subprocess.run) so a cancel request
    # can terminate TOPAS mid-run. Combined stdout/stderr goes to a file, not a
    # PIPE, so a long run's output can't fill a pipe buffer and deadlock the
    # process while we poll
    log_path = run_dir / "topas_stdout.log"
    cancelled = False
    with open(log_path, "w") as lf:
        proc = subprocess.Popen([str(TOPAS_BIN), "run.txt"], cwd=run_dir,
                                env=env, stdout=lf,
                                stderr=subprocess.STDOUT, text=True)
        while True:
            try:
                proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if cancel_cb and cancel_cb():
                    cancelled = True
                    proc.terminate()          # SIGTERM: let TOPAS unwind
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()           # still alive -> SIGKILL
                        proc.wait()
                    break
    wall = time.time() - t0
    out_text = log_path.read_text(errors="replace")

    if cancelled:
        # A terminated run has no usable CSVs; return a not-ok result (returncode
        # != 0, no dose) so the convergence loop and the runner mark the job
        # cancelled rather than trying to parse a half-written output.
        log_tail = "[cancelled] " + "\n".join(out_text.splitlines()[-24:])
        if not keep:
            shutil.rmtree(run_dir, ignore_errors=True)
        return RunResult(spec=spec, tier=tier, run_dir=run_dir,
                         returncode=proc.returncode or -15, wall_seconds=wall,
                         log_tail=log_tail)

    results = parse_results(run_dir)
    # Secondary-neutron dose fraction on the PRIMARY CrewSkin lining, taken before
    # secondaries fold in so numerator and denominator share the one basis. It is a
    # ratio of two dose-equivalents from the same run, so flux/gauge normalisation
    # cancels. Exact for the dome (single shell, no secondary lining); representative for cylinder/quonset, whose
    # secondary linings fold into the reported skin dose but not this ratio.
    _neu = results.pop("skin_doseeq_neutron_sv", None)
    _base_eq = results.get("skin_doseeq_sv")
    results["neutron_doseeq_fraction"] = (
        _neu / _base_eq if (_neu is not None and _base_eq) else None)
    _pop_entry_channel_fractions(results)
    _fold_secondary_into_skin(spec, results)
    log_tail = "\n".join(out_text.splitlines()[-25:])
    result = RunResult(spec=spec, tier=tier, run_dir=run_dir,
                       returncode=proc.returncode, wall_seconds=wall,
                       log_tail=log_tail, **results)
    if not keep and result.ok:
        shutil.rmtree(run_dir, ignore_errors=True)
    return result


def write_vis_run(spec: HabitatSpec, run_dir: Optional[Path] = None,
                  tier: RunTier = VIS_TIER, mode: str = "oglx",
                  beam_radius_cm: Optional[float] = None,
                  beam_spot_cm: float = DEFAULT_BEAM_SPOT_CM, seed: int = 1,
                  filename: str = "run.txt") -> Path:
    """Assemble a habitat run with a viewer, but do NOT execute it --
    visualisation is a foreground, user-launched activity.

    Builds the same design as run_design (multi-layer walls, regolith, GCR
    source) with a low primary count so the cascade is legible. `mode`:
      "oglx" (default) live OpenGL window via raw GLX  -- most robust on WSL,
      "qt"            live OpenGL window via Qt         -- richest if GL is happy,
      "vrml"          headless; writes g4_*.wrl to open in a Windows 3D viewer.
    Returns the path to the run file. Launch a live window yourself:

        export TOPAS_G4_DATA_DIR=~/G4Data DISPLAY=:0
        cd <run_dir> && ~/topas/bin/topas <filename>
    """
    spec.validate()
    if beam_radius_cm is None:
        beam_radius_cm = beam_radius_for(spec)
    if run_dir is None:
        run_dir = TOPAS_ROOT / f"vis_{spec.safe_name}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # includeFile is CWD-relative, so the includes must sit beside the run file
    write_environment(run_dir, tier)
    generate_source(run_dir, tier, beam_radius_cm, beam_spot_cm)

    param_file = run_dir / filename
    param_file.write_text(build_parameter_file(
        spec, tier, source_include="gcr_source.txt",
        env_include="lunar_environment.txt", beam_radius_cm=beam_radius_cm,
        beam_spot_cm=beam_spot_cm,
        threads=1, seed=seed, viewer=mode))   # threads=1: viewer is single-threaded
    return param_file


if __name__ == "__main__":
    # Smoke test: run the default dome at quick-look statistics.
    from .spec import default_spec
    spec = default_spec()
    print(f"Running {spec.name}: {spec.shape} r={spec.inner_radius_cm}cm "
          f"wall={spec.total_wall_cm}cm ({spec.areal_density_gcm2():.0f} g/cm2)")
    res = run_design(spec, QUICK_LOOK)
    print(f"rc={res.returncode}  wall={res.wall_seconds:.1f}s  dir={res.run_dir}")
    print(f"dose={res.dose_gy}  trans={res.transmission}")
    if not res.ok:
        print("--- log tail ---\n" + res.log_tail)
