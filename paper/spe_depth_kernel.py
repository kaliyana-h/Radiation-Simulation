#!/usr/bin/env python3
"""SPE proton response kernel on a depth grid (candidate; replaces one-wall kernel).

Why. The shipped SPE kernel (lunarsim/data/spe_proton_kernel.json) was transported
through ONE wall, the 147.5 g/cm2 calibration dome, and its nodes start at 430 MeV,
the just-penetrating energy for that wall. Any design outside 110-184 g/cm2 is
therefore "NOT ASSESSED": a thinner wall lets through protons the kernel never saw,
and a thicker one is folded as if it were 147.5.

What this builds. The GCR thin-wall kernel method (lunarsim.kernel_gen), applied to
SPE protons:
  * concentric Al SHELL wall around the 15 cm water organ-shell phantom (production
    kernel_gen geometry; the per-element GCR kernel also transports through Al);
  * a DEPTH GRID of walls (default 0-200 g/cm2) instead of one wall;
  * one common dense proton node grid from 10 MeV to 20 GeV at every depth, so
    sub-penetrating protons and their secondaries are always sampled
    (no penetration gating; stopped protons are cheap);
  * three scorers per organ shell: DoseToMedium (D), DoseEquivalent_ICRP (I) and
    DoseEquivalent_NASA (N, same transport, Cucinotta Q);
  * beam spot scaled per depth to cover the shell's outer radius (the spot45
    lesson: an under-lit rim loses lateral in-scatter), with histories scaled
    ~(spot/22)^2 so the per-run fluence stays near the production value;
  * R = D / phi_ff, phi_ff = the exact free-field scalar fluence of the run.

NORMALISATION. No CAL. R is per unit free-field scalar fluence, the same convention
as the GCR thin-wall kernel. The event fluence it is folded against is the event's
Koldobskiy et al. 2021 spectrum (make_source.k2021_*; King-1974 before 2026-11-29)
times SKY_FRACTION:
  1.0 (default) = the shipped convention: the event arrives as a beam/cone from a
                  Sun above the horizon, so the whole anchor reaches the habitat;
  0.5           = isotropic free-space event with the Moon blocking 2 pi
                  (the HZETRN/OLTARIS lunar-surface convention).
The report prints both. Which one the GUI uses is a decision for later.

KNOWN LIMITS (also stamped into the JSON meta):
  * spherical shell, vacuum world: no lunar floor, so no ground albedo neutrons
    (same as the GCR kernel);
  * the Al kernel stands in for any wall material without its own kernel
    (see PER-MATERIAL below);
  * the K2021 fits are valid above 15 MeV and extrapolated below (10-15 MeV),
    which matters only for the skin behind walls under ~1 g/cm2.

TARGET-BLIND: no external dose enters. The acceptance reads are internal:
per-node dose fractions, a node-thinning check, and a report-only comparison with
the shipped one-wall kernel at 147.5 g/cm2.

The output is a CANDIDATE file (lunarsim/data/spe_proton_kernel_depth.json). Wiring
it into dosimetry.fold_spe is a separate step and the user's decision.

Usage (PC, from ~/topas):
  .venv/bin/python paper/spe_depth_kernel.py emit --out runs/spe_depth
  export TOPAS_G4_DATA_DIR=~/G4Data
  bash runs/spe_depth/run_all.sh 2>&1 | tee runs/spe_depth.log
  .venv/bin/python paper/spe_depth_kernel.py collect --out runs/spe_depth
  .venv/bin/python paper/spe_depth_kernel.py report | tee paper/spe_depth_kernel_report.txt

Top-up (densify the node grid at each depth's range threshold, then merge):
  .venv/bin/python paper/spe_depth_kernel.py topup --dry-run
  .venv/bin/python paper/spe_depth_kernel.py topup --out runs/spe_depth_topup
  bash runs/spe_depth_topup/run_all.sh 2>&1 | tee runs/spe_depth_topup.log
  .venv/bin/python paper/spe_depth_kernel.py merge --out runs/spe_depth_topup
  .venv/bin/python paper/spe_depth_kernel.py report | tee paper/spe_depth_kernel_report.txt

PER-MATERIAL (2026-12-01). `--material polyethylene|evasuit` (BEFORE the subcommand)
builds the same kernel through the real wall material: same phantom, nodes, seeds
and scorers; depth grids poly 0-75 g/cm2 (geometry cap), evasuit 0-2 g/cm2. Run names
carry the material; output is ..._poly_candidate.json / ..._eva_candidate.json and
the report adds material/Al ratios at equal g/cm2 (bare point must be ~1). A
`threshold` batch (CSDA-placed nodes around each depth's range threshold, Bethe
ranges used only for node placement) is emitted with the base batch so fewer top-up
passes are needed. The whole sequence is paper/run_spe_material.sh:
  bash paper/run_spe_material.sh evasuit 2>&1 | tee runs/spe_eva.log
`adddepths` measures extra depths INSIDE an existing grid (base nodes + that depth's
threshold nodes) and merges like a top-up; the material's "add_depths" are its
default and run_spe_material.sh runs them (poly 0.5, 1 g/cm2).
`adddepths --extend` measures depths ABOVE the grid the same way (default: the
material's "extend_depths", poly 100/150/200 g/cm2 = the Al grid's deep end). Walls
that no longer fit the 200 cm source sphere get a larger stand-off (beam_radius_cm);
the whole sequence is paper/run_spe_poly_extend.sh (2026-12-09); any material:
MATERIAL=water bash paper/run_spe_extend.sh (2026-12-26).
Promote with git mv to spe_proton_kernel_depth_{poly,eva}.json; dosimetry then folds
>=80%-family designs inside the grid on it (no amber), everything else on Al.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lunarsim.kernel_gen import config, generate, templates  # noqa: E402

MATERIAL = "aluminium"
DEPTHS_GCM2 = [0.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0]
NODES_MEV = [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 85.0, 100.0,
             120.0, 140.0, 170.0, 200.0, 240.0, 290.0, 350.0, 420.0, 500.0, 600.0,
             720.0, 870.0, 1050.0, 1300.0, 1600.0, 2100.0, 3000.0, 5000.0, 9000.0,
             20000.0]
SEEDS = 8
HIST0 = 8                 # histories per beam at the 22 cm production spot
SPOT_MARGIN = 1.35        # spot >= 1.35 x shell outer radius (spot45: 45/33.5)
SPOT_STEP_CM = 5.0
QUANTS = ("D", "I", "N")
SCORERS = {"D": "DoseToMedium", "I": "DoseEquivalent_ICRP", "N": "DoseEquivalent_NASA"}
SKY_FRACTION = 1.0        # report convention (beamed); the GUI default is 0.5 = isotropic 2 pi
DATA = REPO_ROOT / "lunarsim" / "data"
DEST = DATA / "spe_proton_kernel_depth.json"
AL_DEST = DEST
SHIPPED = DATA / "spe_proton_kernel.json"
WORLD_HALF_CM = config.BEAM_RADIUS_CM + 50.0
WORLD_MARGIN_CM = WORLD_HALF_CM - config.BEAM_RADIUS_CM
STANDOFF_STEP_CM = 50.0

# Per-material wall kernels (2026-12-01). Same shell geometry, phantom, node grid,
# scorers and seeds; only the wall material and the depth grid change. Each output
# is a CANDIDATE; promote with git mv to the "shipped" name (dosimetry picks it up
# when present). Depth grids stop where the geometry allows (R_out < source sphere,
# spot inside the world): polyethylene 75 g/cm2 is R_out 94.8 cm, spot 130 cm.
# The suit grid brackets the 0.28 g/cm2 two-layer suit (and a doubled suit).
# "add_depths": measured after the base grid (adddepths subcommand). Poly gained 0.5
# and 1 g/cm2 on 2026-12-02: the 0-2 interval was interpolated, and nodes with
# R(2) = 0 fell linearly to zero, so Aug-1972 skin at 1.88 g/cm2 read 2.45x the value
# at 2.00. Kept separate from "depths" so the finished base batch still matches.
# "extend_depths": measured ABOVE the grid (adddepths --extend). Poly 100/150/200 on
# 2026-12-09: thicker poly walls folded on the Al kernel, so the Feb-1956 BFO stepped
# +33% between 75 and 76 g/cm2. Those walls need a larger stand-off (beam_radius_cm).
MATERIAL_SETUP = {
    "aluminium": {"depths": list(DEPTHS_GCM2), "dest": AL_DEST, "shipped": AL_DEST},
    "polyethylene": {"depths": [0.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0],
                     "add_depths": [0.5, 1.0],
                     "extend_depths": [100.0, 150.0, 200.0],
                     "dest": DATA / "spe_proton_kernel_depth_poly_candidate.json",
                     "shipped": DATA / "spe_proton_kernel_depth_poly.json"},
    # Water (2026-12-20): storm-shelter / water-wall designs fold on Al today. Poly's
    # grid with 0.5 and 1 in the base batch (no separate adddepths step); 100-200 are
    # extend_depths (larger stand-off), run later only if thick water walls matter.
    "water": {"depths": [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0],
              "extend_depths": [100.0, 150.0, 200.0],
              "dest": DATA / "spe_proton_kernel_depth_water_candidate.json",
              "shipped": DATA / "spe_proton_kernel_depth_water.json"},
    "evasuit": {"depths": [0.0, 0.25, 0.5, 1.0, 2.0],
                "dest": DATA / "spe_proton_kernel_depth_eva_candidate.json",
                "shipped": DATA / "spe_proton_kernel_depth_eva.json"},
}


def set_material(material: str) -> None:
    """Point the module (run names, manifests, default depths and output) at one wall
    material. Aluminium is the default and leaves every Al name byte-identical."""
    global MATERIAL, DEPTHS_GCM2, DEST
    if material not in MATERIAL_SETUP:
        raise SystemExit(f"unknown material {material!r}; one of {sorted(MATERIAL_SETUP)}")
    MATERIAL = material
    DEPTHS_GCM2 = list(MATERIAL_SETUP[material]["depths"])
    DEST = MATERIAL_SETUP[material]["dest"]


# --------------------------------------------------------------------------
# Phantom (2026-12-08). The production phantom is the 15 cm kernel_gen water sphere
# (config.SHELLS, organ weights from the reference kernel). Its wT-weighted mean
# isotropic shielding is 13.0 g/cm2 against 15.3 for the ICRP-110 adult phantoms
# (Matthiae, Berger & Reitz 2013, Radiat. Prot. Dosim., Table 1), and its deepest
# point (the centre, x = R = 15) is shallower than stomach, liver, colon, bladder.
# `--phantom r20` builds the same kernel inside a 20 cm sphere (x-bar 10 at the
# surface to 20 at the centre, spanning the ICRP organs 9.7-18.0) with organ weights
# set by placing each ICRP-103 organ in the shell whose mean isotropic shielding is
# nearest that organ's ICRP-110 mean shielding (male/female average). Organ data are
# a published phantom property, not a dose: target-blind. skin/mid/deep keep their
# production DEPTHS (0-0.5, 3-6 holding the 5 cm BFO point, 6-11 cm), so dosimetry
# folds the candidate unchanged. CANDIDATE only; promotion is the user's call.
# --------------------------------------------------------------------------
DEFAULT_PHANTOM = "r15"
# ICRP-103 tissue weight, ICRP-110 male / female mean shielding [g/cm2]
# (Matthiae, Berger & Reitz 2013, Table 1).
ICRP_ORGANS = {
    "remainder": (0.12, 14.3, 13.9), "skin": (0.01, 10.5, 8.8),
    "lungs": (0.12, 15.1, 13.5), "breast": (0.12, 11.9, 11.5),
    "stomach": (0.12, 17.9, 16.0), "thyroid": (0.04, 14.5, 13.3),
    "oesophagus": (0.04, 17.1, 15.2), "colon": (0.12, 17.6, 16.8),
    "bone_surface": (0.01, 12.1, 12.9), "brain": (0.01, 11.6, 10.8),
    "liver": (0.04, 17.9, 15.2), "salivary": (0.01, 11.8, 11.6),
    "red_marrow": (0.12, 17.1, 15.7), "bladder": (0.04, 19.1, 16.9),
    "gonads": (0.08, 15.4, 18.4),
}
# (name, r_inner_cm, r_outer_cm); depth = 20 - r.
SHELLS_R20 = [
    ("core",    0.0,  3.0),   # depth 17-20 cm
    ("d14",     3.0,  6.0),   # depth 14-17
    ("d11",     6.0,  9.0),   # depth 11-14
    ("deep",    9.0, 14.0),   # depth  6-11 (production deep)
    ("mid",    14.0, 17.0),   # depth  3-6  (BFO, 5 cm point)
    ("shallow", 17.0, 19.5),  # depth 0.5-3
    ("skin",   19.5, 20.0),   # depth  0-0.5
]
PHANTOM_SETUP = {
    "r15": {"r_cm": config.PHANTOM_R_CM, "shells": list(config.SHELLS), "tag": "",
            "dest_tag": ""},
    "r20": {"r_cm": 20.0, "shells": SHELLS_R20, "tag": "_p20", "dest_tag": "_p20"},
}
PHANTOM = DEFAULT_PHANTOM
PHANTOM_R_CM = config.PHANTOM_R_CM
SHELLS = list(config.SHELLS)
PHANTOM_TAG = ""


def xbar_point(r: float, R: float) -> float:
    """Mean isotropic water shielding [g/cm2] at radius r in a sphere of radius R:
    1/2 int_{-1}^{1} (r mu + sqrt(r^2 mu^2 + R^2 - r^2)) dmu, closed form
    (R at the centre, R/2 at the surface)."""
    if r <= 0.0:
        return R
    if r >= R:
        return 0.5 * R
    return 0.5 * (R + (R * R - r * r) / (2.0 * r) * math.log((R + r) / (R - r)))


def xbar_shell(r_in: float, r_out: float, R: float, n: int = 400) -> float:
    """Volume (r^2) weighted mean of xbar_point over a shell (midpoint rule)."""
    h = (r_out - r_in) / n
    rs = [r_in + (k + 0.5) * h for k in range(n)]
    w = [r * r for r in rs]
    return sum(wi * xbar_point(r, R) for wi, r in zip(w, rs)) / sum(w)


def organ_assignment(shells=None, R: float | None = None) -> dict:
    """{icrp_organ: (shell, wT, organ_xbar, shell_xbar)}: nearest shell by mean
    isotropic shielding (ICRP-110 male/female average)."""
    shells = SHELLS if shells is None else shells
    R = PHANTOM_R_CM if R is None else R
    xs = {n: xbar_shell(a, b, R) for n, a, b in shells}
    out = {}
    for org, (w, m, f) in ICRP_ORGANS.items():
        x = 0.5 * (m + f)
        sh = min(xs, key=lambda n: abs(xs[n] - x))
        out[org] = (sh, w, x, xs[sh])
    return out


def phantom_organs() -> list:
    """[(shell, w)] for the kernel meta, every shell listed (dosimetry folds exactly
    the shells named here, so skin/mid/deep must appear even at weight 0)."""
    if PHANTOM == DEFAULT_PHANTOM:
        return [tuple(o) for o in config.organs_from_reference()]
    w = {n: 0.0 for n, _, _ in SHELLS}
    for sh, wt, _x, _xs in organ_assignment().values():
        w[sh] += wt
    tot = sum(w.values())
    return [(n, round(w[n] / tot, 6)) for n, _, _ in SHELLS]


def phantom_meta() -> dict:
    return {"name": PHANTOM, "r_cm": PHANTOM_R_CM,
            "shells": [[n, a, b, round(xbar_shell(a, b, PHANTOM_R_CM), 4)]
                       for n, a, b in SHELLS],
            "shell_columns": ["name", "r_inner_cm", "r_outer_cm", "xbar_gcm2"],
            "organ_assignment": {o: list(v) for o, v in organ_assignment().items()},
            "organ_columns": ["shell", "wT", "icrp110_mean_shielding_gcm2", "shell_xbar_gcm2"],
            "organ_source": ("Matthiae, Berger & Reitz 2013 Table 1: ICRP-103 wT, "
                             "ICRP-110 male/female mean organ shielding (average)")}


def _tagged(path: Path, tag: str) -> Path:
    """lunarsim/data/x_candidate.json -> x{tag}_candidate.json; x.json -> x{tag}_candidate.json."""
    stem = path.stem
    if stem.endswith("_candidate"):
        stem = stem[: -len("_candidate")]
    return path.with_name(f"{stem}{tag}_candidate.json")


def set_phantom(name: str) -> None:
    """Point shells, phantom radius, run names and the output at one phantom. Call
    AFTER set_material. r15 (default) leaves every name and param file unchanged."""
    global PHANTOM, PHANTOM_R_CM, SHELLS, PHANTOM_TAG, THRESH_WATER_GCM2, DEST
    if name not in PHANTOM_SETUP:
        raise SystemExit(f"unknown phantom {name!r}; one of {sorted(PHANTOM_SETUP)}")
    ps = PHANTOM_SETUP[name]
    r = float(ps["r_cm"])
    lo = 0.0
    for n, a, b in sorted(ps["shells"], key=lambda t: t[1]):
        if abs(a - lo) > 1e-9 or b <= a:
            raise SystemExit(f"phantom {name}: shells do not tile [0, {r:g}] at {n}")
        lo = b
    if abs(lo - r) > 1e-9:
        raise SystemExit(f"phantom {name}: shells end at {lo:g}, not {r:g}")
    PHANTOM, PHANTOM_R_CM, SHELLS, PHANTOM_TAG = name, r, list(ps["shells"]), ps["tag"]
    THRESH_WATER_GCM2 = 2.0 * r
    DEST = (MATERIAL_SETUP[MATERIAL]["dest"] if not ps["dest_tag"]
            else _tagged(MATERIAL_SETUP[MATERIAL]["dest"], ps["dest_tag"]))


# --------------------------------------------------------------------------
# CSDA range (Bethe, no shell/density corrections) -- used ONLY to place extra
# energy nodes around each depth's range threshold before the first run, so the
# per-material kernels need fewer top-up passes. It never enters a dose.
# --------------------------------------------------------------------------
_ELEMENT_ZA_I = {"Hydrogen": (0.99212, 19.2), "Carbon": (0.49955, 81.0),
                 "Nitrogen": (0.49976, 82.0), "Oxygen": (0.50002, 95.0),
                 "Fluorine": (0.47372, 115.0), "Chlorine": (0.47951, 174.0),
                 "Aluminum": (0.48181, 166.0)}
_ZA_I = {"aluminium": (0.48181, 166.0), "polyethylene": (0.57034, 57.4),
         "water": (0.55509, 75.0)}
_MP, _ME = 938.272, 0.510999


def _za_i(material: str) -> tuple:
    if material in _ZA_I:
        return _ZA_I[material]
    defn = config.MATERIALS[material]["defn"]
    comps = [c.strip('"') for c in defn[0].split("=")[1].split()[1:]]
    fr = [float(x) for x in defn[1].split("=")[1].split()[1:]]
    tot = sum(fr)
    za = sum(f / tot * _ELEMENT_ZA_I[c][0] for c, f in zip(comps, fr))
    lni = sum(f / tot * _ELEMENT_ZA_I[c][0] * math.log(_ELEMENT_ZA_I[c][1])
              for c, f in zip(comps, fr)) / za
    return za, math.exp(lni)


def _stopping(e_mev: float, za: float, i_ev: float) -> float:
    """Proton mass stopping power [MeV cm^2/g] (Bethe)."""
    g = 1.0 + e_mev / _MP
    b2 = 1.0 - 1.0 / (g * g)
    r = _ME / _MP
    tmax = 2 * _ME * b2 * g * g / (1 + 2 * g * r + r * r)
    arg = 2 * _ME * b2 * g * g * tmax / (i_ev * 1e-6) ** 2
    return 0.307075 * za / b2 * (0.5 * math.log(arg) - b2)


def csda_range(e_mev: float, material: str, steps: int = 400) -> float:
    """CSDA range [g/cm^2] from 1 MeV up (the <1 MeV residual is negligible here)."""
    if e_mev <= 1.0:
        return 0.0
    za, i_ev = _za_i(material)
    x0, x1 = math.log(1.0), math.log(e_mev)
    h = (x1 - x0) / steps
    tot = 0.0
    for k in range(steps + 1):
        e = math.exp(x0 + k * h)
        w = 0.5 if k in (0, steps) else 1.0
        tot += w * e / _stopping(e, za, i_ev)
    return tot * h


def energy_for_range(r_gcm2: float, material: str) -> float:
    """Inverse of csda_range by bisection (1 MeV - 20 GeV)."""
    lo, hi = 1.0, 2.0e4
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if csda_range(mid, material) < r_gcm2:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


THRESH_WATER_GCM2 = 2.0 * config.PHANTOM_R_CM   # a full phantom chord (set_phantom)
THRESH_SPLIT = 3                                # each window interval -> 3 (2 new nodes)
THRESH_PAD = 1.1


def threshold_window(wall_gcm2: float, material: str | None = None) -> tuple:
    """(E_lo, E_hi) MeV: from just penetrating the wall to crossing the whole phantom
    behind it. R(E) climbs steeply over this window (each shell switches on)."""
    material = material or MATERIAL
    e_lo = energy_for_range(wall_gcm2, material) if wall_gcm2 > 0 else NODES_MEV[0]
    e_res = energy_for_range(THRESH_WATER_GCM2, "water")
    e_hi = energy_for_range(wall_gcm2 + csda_range(e_res, material), material)
    return e_lo, e_hi


def threshold_plan(depths=None, nodes=NODES_MEV, seeds: int = SEEDS,
                   split: int = THRESH_SPLIT, material: str | None = None) -> dict:
    """{wall: [(E, 1, seeds), ...]}: new nodes splitting every base interval that
    overlaps the depth's threshold window (padded x1.1 each side)."""
    depths = DEPTHS_GCM2 if depths is None else depths
    plan = {}
    for d in depths:
        lo, hi = threshold_window(d, material)
        lo, hi = lo / THRESH_PAD, hi * THRESH_PAD
        new = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            if b > lo and a < hi:
                new += split_interval(a, b, split)
        if new:
            plan[float(d)] = [(e, 1, seeds) for e in new]
    return plan


# --------------------------------------------------------------------------
# geometry / illumination
# --------------------------------------------------------------------------
def shell_outer_cm(wall_gcm2: float, material: str | None = None) -> float:
    material = material or MATERIAL
    return PHANTOM_R_CM + wall_gcm2 / config.MATERIALS[material]["density"]


def spot_cm(wall_gcm2: float, material: str | None = None) -> float:
    """Disc radius covering the shell rim with margin, never below production 22."""
    material = material or MATERIAL
    need = SPOT_MARGIN * shell_outer_cm(wall_gcm2, material)
    return max(float(config.BEAM_SPOT_CM), SPOT_STEP_CM * math.ceil(need / SPOT_STEP_CM))


def beam_radius_cm(wall_gcm2: float, material: str | None = None) -> float:
    """Source stand-off. The production 200 cm sphere wherever it fits (every Al, suit
    and poly <= 75 g/cm2 run is unchanged); otherwise the smallest 50 cm step with
    R_out < R and the spot rim inside a world of half-width R + 50. The discs fire
    parallel beams through vacuum, so the stand-off does not change what reaches the
    shell (phi_ff depends on spot and histories only)."""
    material = material or MATERIAL
    r_out = shell_outer_cm(wall_gcm2, material)
    spot = spot_cm(wall_gcm2, material)
    R = float(config.BEAM_RADIUS_CM)
    m = WORLD_MARGIN_CM
    def fits(r):
        return r_out < r and math.hypot(r, spot) < r + m
    if fits(R):
        return R
    need = max(r_out, (spot * spot - m * m) / (2.0 * m))
    R = STANDOFF_STEP_CM * math.ceil(need / STANDOFF_STEP_CM)
    while not fits(R):
        R += STANDOFF_STEP_CM
    return R


def world_half_cm(wall_gcm2: float, material: str | None = None) -> float:
    return beam_radius_cm(wall_gcm2, material) + WORLD_MARGIN_CM


def histories(wall_gcm2: float, hist0: int = HIST0, material: str | None = None) -> int:
    """Per-beam histories, scaled with spot area so per-run fluence ~ constant."""
    s = spot_cm(wall_gcm2, material)
    return max(hist0, int(round(hist0 * (s / config.BEAM_SPOT_CM) ** 2)))


def phi_ff(wall_gcm2: float, hist0: int = HIST0, material: str | None = None) -> float:
    return templates.phi_ff(spot_cm(wall_gcm2, material), histories(wall_gcm2, hist0, material))


def csv_name(organ: str, q: str) -> str:
    return f"{organ}_{q}"


def run_name(wall_gcm2: float, node: int, seed: int) -> str:
    return f"spe_{MATERIAL}{PHANTOM_TAG}_w{wall_gcm2:g}_n{node}_s{seed}"


def build_param_file(wall_gcm2: float, energy_mev: float, seed: int, threads: int = 1,
                     hist0: int = HIST0, material: str | None = None) -> str:
    """One mono-energetic proton run: kernel_gen shell geometry + D/I/N scorers."""
    material = material or MATERIAL
    mat = config.MATERIALS[material]
    spot = spot_cm(wall_gcm2, material)
    hist = histories(wall_gcm2, hist0, material)
    r_out = shell_outer_cm(wall_gcm2, material)
    beam_r = beam_radius_cm(wall_gcm2, material)
    world = world_half_cm(wall_gcm2, material)
    if r_out >= beam_r:
        raise ValueError(f"wall {wall_gcm2:g} g/cm2 reaches the source sphere")
    if math.hypot(beam_r, spot) >= world:
        raise ValueError(f"{spot:g} cm spot leaves the world")
    L = [
        "# ============================================================",
        "# SPE proton response-kernel run (paper/spe_depth_kernel.py)",
        f"#   wall={wall_gcm2:g} g/cm^2 {material} shell  R_out={r_out:.3f} cm",
    ] + ([f"#   phantom {PHANTOM}: water sphere R={PHANTOM_R_CM:g} cm"]
         if PHANTOM != DEFAULT_PHANTOM else []) + [
        f"#   proton E={energy_mev:g} MeV  seed={seed}",
        f"#   rings{config.RINGS} x az{config.AZIMUTH} x hist{hist}  beam_spot={spot:g} cm",
    ] + ([f"#   source stand-off {beam_r:g} cm (wall beyond the 200 cm sphere)"]
         if beam_r != config.BEAM_RADIUS_CM else []) + [
        f"#   phi_ff={templates.phi_ff(spot, hist):.6g} /cm^2",
        "# ============================================================",
        "",
        f"i:Ts/Seed            = {seed}",
        f"i:Ts/NumberOfThreads = {threads}",
        'b:Ts/PauseBeforeQuit = "False"',
        "i:Ts/ShowHistoryCountAtInterval = 0",
        f's:Ph/Default/Type = "{config.PHYSICS}"',
        "",
        's:Ge/World/Type      = "TsBox"',
        's:Ge/World/Material  = "Vacuum"',
        f"d:Ge/World/HLX       = {world:.1f} cm",
        f"d:Ge/World/HLY       = {world:.1f} cm",
        f"d:Ge/World/HLZ       = {world:.1f} cm",
        'b:Ge/World/Invisible = "true"',
        "",
    ]
    if mat["defn"]:
        L.extend(mat["defn"] + [""])
    if wall_gcm2 > 0:
        L += ['s:Ge/Wall/Type     = "TsSphere"',
              's:Ge/Wall/Parent   = "World"',
              f's:Ge/Wall/Material = "{mat["topas"]}"',
              f"d:Ge/Wall/RMin     = {PHANTOM_R_CM:.4f} cm",
              f"d:Ge/Wall/RMax     = {r_out:.4f} cm",
              'b:Ge/Wall/Invisible = "true"', ""]
    for name, r_in, r_o in SHELLS:
        comp = "Shell_" + name
        L += [f's:Ge/{comp}/Type     = "TsSphere"',
              f's:Ge/{comp}/Parent   = "World"',
              f's:Ge/{comp}/Material = "G4_WATER"',
              f"d:Ge/{comp}/RMin     = {r_in:.4f} cm",
              f"d:Ge/{comp}/RMax     = {r_o:.4f} cm"]
        for q in QUANTS:
            sc = f"{comp}_{q}"
            L += [f's:Sc/{sc}/Quantity   = "{SCORERS[q]}"',
                  f's:Sc/{sc}/Component  = "{comp}"',
                  f's:Sc/{sc}/OutputFile = "{csv_name(name, q)}"',
                  f's:Sc/{sc}/OutputType = "csv"',
                  f's:Sc/{sc}/IfOutputFileAlreadyExists = "Overwrite"']
        L.append("")
    L += [f"d:Ge/BeamRadius = {beam_r:.1f} cm",
          f"d:So/BeamSpot   = {spot:.1f} cm", ""]
    for idx, (phi, theta) in enumerate(templates._ring_directions()):
        grp, src = templates._ring_groups(idx, phi, theta)
        tag = f"K{idx}"
        L += grp + [
            f's:So/{tag}/Type      = "Beam"',
            f's:So/{tag}/Component = "{src}"',
            f's:So/{tag}/BeamParticle = "proton"',
            f"d:So/{tag}/BeamEnergy = {energy_mev:.6g} MeV",
            f"u:So/{tag}/BeamEnergySpread = 0.0",
            f's:So/{tag}/BeamPositionDistribution = "Flat"',
            f's:So/{tag}/BeamPositionCutoffShape  = "Ellipse"',
            f"d:So/{tag}/BeamPositionCutoffX      = So/BeamSpot cm",
            f"d:So/{tag}/BeamPositionCutoffY      = So/BeamSpot cm",
            f's:So/{tag}/BeamAngularDistribution  = "None"',
            f"i:So/{tag}/NumberOfHistoriesInRun   = {hist}",
            ""]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------
# emit / collect
# --------------------------------------------------------------------------
def emit(out: Path, depths=None, nodes=NODES_MEV, seeds: int = SEEDS,
         threads: int = 1, hist0: int = HIST0) -> int:
    depths = DEPTHS_GCM2 if depths is None else depths
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    man = {"material": MATERIAL, "phantom": PHANTOM,
           "depths_gcm2": [float(d) for d in depths],
           "nodes_mev": [float(e) for e in nodes], "seeds": seeds, "threads": threads,
           "hist0": hist0, "spot_margin": SPOT_MARGIN, "physics": config.PHYSICS,
           "points": [{"wall_gcm2": float(d), "beam_spot_cm": spot_cm(d),
                       "histories": histories(d, hist0), "phi_ff_cm2": phi_ff(d, hist0)}
                      for d in depths],
           "runs": []}
    for d in depths:
        for j, e in enumerate(nodes):
            for seed in range(1, seeds + 1):
                rn = run_name(d, j, seed)
                (runs / rn).mkdir(exist_ok=True)
                (runs / rn / "run.txt").write_text(
                    build_param_file(d, e, seed, threads, hist0))
                man["runs"].append({"name": rn, "wall_gcm2": float(d), "node": j,
                                    "seed": seed})
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    generate._write_runner(out)
    n = len(man["runs"])
    prim = sum(config.RINGS * config.AZIMUTH * p["histories"] for p in man["points"])
    print(f"{n} runs ({len(depths)} depths x {len(nodes)} nodes x {seeds} seeds) -> {out}")
    for p in man["points"]:
        print(f"  {p['wall_gcm2']:6g} g/cm2  spot {p['beam_spot_cm']:5g} cm  "
              f"hist {p['histories']:4d}/beam  phi_ff {p['phi_ff_cm2']:.4g} /cm2")
    print(f"  primaries per seed per node summed over depths: {prim}")
    return n


def _missing(out: Path, man: dict) -> list:
    organ0 = SHELLS[0][0]
    return [r["name"] for r in man["runs"]
            if not all((out / "runs" / r["name"] / f"{csv_name(organ0, q)}.csv").exists()
                       for q in QUANTS)]


def collect(out: Path, dest: Path | None = None) -> dict:
    dest = DEST if dest is None else dest
    man = json.loads((out / "manifest.json").read_text())
    if man.get("material") != MATERIAL:
        raise SystemExit(f"{out}: manifest material {man.get('material')!r} != {MATERIAL!r}")
    if man.get("phantom", DEFAULT_PHANTOM) != PHANTOM:
        raise SystemExit(f"{out}: manifest phantom {man.get('phantom', DEFAULT_PHANTOM)!r} "
                         f"!= {PHANTOM!r} (pass --phantom before the subcommand)")
    miss = _missing(out, man)
    if miss:
        raise SystemExit(f"{out}: {len(miss)} runs have no output, e.g. {miss[:3]}")
    organs = [s[0] for s in SHELLS]
    nodes, seeds = man["nodes_mev"], man["seeds"]
    points = []
    for p in man["points"]:
        d, phi = p["wall_gcm2"], p["phi_ff_cm2"]
        if abs(phi - templates.phi_ff(p["beam_spot_cm"], p["histories"])) > 1e-12 * phi:
            raise SystemExit(f"{out}: phi_ff at {d:g} inconsistent with spot/histories")
        R = {o: {q: [0.0] * len(nodes) for q in QUANTS} for o in organs}
        S = {o: {q: [0.0] * len(nodes) for q in QUANTS} for o in organs}
        for j in range(len(nodes)):
            for o in organs:
                for q in QUANTS:
                    vals = []
                    for seed in range(1, seeds + 1):
                        f = out / "runs" / run_name(d, j, seed) / f"{csv_name(o, q)}.csv"
                        v = generate._read_scalar_csv(f)
                        if v is None:
                            raise SystemExit(f"unreadable scorer output {f}")
                        vals.append(v / phi)
                    R[o][q][j] = statistics.fmean(vals)
                    S[o][q][j] = (statistics.stdev(vals) / math.sqrt(len(vals))
                                  if len(vals) > 1 else 0.0)
        points.append({**p, "seeds": seeds, "sem_estimator": "sample", "R": R, "Rsem": S})
    K = {"meta": {
            "species": "H", "material": MATERIAL, "wall_geometry": "shell",
            "physics": man["physics"], "nodes_mev": nodes,
            "depths_gcm2": man["depths_gcm2"], "hist0": man["hist0"],
            "spot_margin": man["spot_margin"],
            "organs": [[o, w] for o, w in phantom_organs()],
            "units": "R [Gy cm^2] per unit free-field scalar fluence (D, I, N)",
            "normalisation": ("no CAL; fold against event fluence x sky fraction "
                              "(1.0 directional / 0.5 isotropic 2pi)"),
            "limits": ([f"spherical {MATERIAL} shell, vacuum world: no lunar floor albedo"]
                       + (["Al stands in for every wall material"]
                          if MATERIAL == "aluminium" else
                          [f"{MATERIAL} transport; folds walls of its family only"])
                       + [
                       "K2021 spectrum extrapolated below 15 MeV (10-15 MeV slice)"]
                       + ([f"{PHANTOM_R_CM:g} cm water sphere; organ weights from ICRP-110 "
                           "mean organ shielding (phantom_meta)"]
                          if PHANTOM != DEFAULT_PHANTOM else [])),
            "provenance": generate._provenance(),
            "status": "CANDIDATE (paper/spe_depth_kernel.py); not wired into fold_spe",
            **({"phantom": phantom_meta()} if PHANTOM != DEFAULT_PHANTOM else {})},
         "H": {"points": points}}
    dest.write_text(json.dumps(K, indent=2))
    print(f"collected {len(points)} depths x {len(nodes)} nodes -> {dest}")
    return K


# --------------------------------------------------------------------------
# fold (report-side; bin-fold twin of the log-log fold dosimetry.fold_spe now ships)
# --------------------------------------------------------------------------
def bin_edges(nodes: list) -> list:
    return ([nodes[0]] + [math.sqrt(nodes[j] * nodes[j + 1]) for j in range(len(nodes) - 1)]
            + [nodes[-1]])


def _k2021_bins(event: str, edges: list) -> list:
    """Exact Koldobskiy et al. 2021 fluence [/cm^2] between consecutive edges."""
    from lunarsim import dosimetry
    F = [dosimetry._load_make_source().k2021_integral(event, e) for e in edges]
    return [a - b for a, b in zip(F[:-1], F[1:])]


def bin_fluence(event: str, nodes: list) -> list:
    """Event proton fluence [/cm^2] per node bin (shipped K2021 spectrum)."""
    return _k2021_bins(event, bin_edges(nodes))


def interp_point(K: dict, wall: float) -> dict:
    """R/Rsem at an arbitrary wall: log-linear in depth between bracketing points
    (linear where either end is zero). Outside the grid -> ValueError.
    Off-grid DOSES use dosimetry._spe_depth_interp (fold, then interpolate): a fold
    of this per-node blend reads low mid-interval (see that docstring)."""
    pts = sorted(K["H"]["points"], key=lambda p: p["wall_gcm2"])
    ws = [p["wall_gcm2"] for p in pts]
    if not ws[0] <= wall <= ws[-1]:
        raise ValueError(f"wall {wall:g} outside kernel grid {ws[0]:g}-{ws[-1]:g} g/cm2")
    for p in pts:
        if p["wall_gcm2"] == wall:
            return {"R": p["R"], "Rsem": p["Rsem"], "filled": list(p.get("filled_mev", []))}
    i = next(k for k in range(1, len(ws)) if ws[k] > wall)
    a, b = pts[i - 1], pts[i]
    t = (wall - ws[i - 1]) / (ws[i] - ws[i - 1])

    def mix(x, y):
        if x > 0 and y > 0:
            return math.exp((1 - t) * math.log(x) + t * math.log(y))
        return (1 - t) * x + t * y

    out = {"R": {}, "Rsem": {},
           "filled": sorted(set(a.get("filled_mev", [])) | set(b.get("filled_mev", [])))}
    for o in a["R"]:
        out["R"][o] = {q: [mix(x, y) for x, y in zip(a["R"][o][q], b["R"][o][q])]
                       for q in a["R"][o]}
        out["Rsem"][o] = {q: [math.hypot((1 - t) * x, t * y) for x, y in
                              zip(a["Rsem"][o][q], b["Rsem"][o][q])] for q in a["Rsem"][o]}
    return out


def fold(point: dict, pb: list, sky: float = SKY_FRACTION) -> dict:
    """{organ: {q: (dose, sem, max_node_fraction)}} for one depth."""
    res = {}
    for o, Rq in point["R"].items():
        res[o] = {}
        for q, R in Rq.items():
            terms = [r * f * sky for r, f in zip(R, pb)]
            val = sum(terms)
            sem = math.sqrt(sum((s * f * sky) ** 2 for s, f in zip(point["Rsem"][o][q], pb)))
            res[o][q] = (val, sem, max(terms) / val if val > 0 else 0.0)
    return res


def _spectrum(event: str):
    """(dN/dE callable [/cm^2/MeV], scale=1) of the shipped K2021 spectrum."""
    from lunarsim import dosimetry
    ms = dosimetry._load_make_source()
    return (lambda e: ms.k2021_dNdE(event, e)), 1.0


def loglog_weights(event: str, nodes: list, m: int = 48) -> list:
    """Per node-interval quadrature [(t_k, w_k)]: fluence weights w_k [/cm^2] at
    fractional log-E positions t_k between nodes j and j+1 (exact K2021 sub-bin
    fluence, identical to dosimetry._spe_loglog_weights(model="k2021"))."""
    out = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        g = [a * (b / a) ** (k / m) for k in range(m + 1)]
        w = _k2021_bins(event, g)
        out.append([(math.log(math.sqrt(g[k] * g[k + 1]) / a) / math.log(b / a), w[k])
                    for k in range(m)])
    return out


def fold_loglog(point: dict, weights: list, sky: float = SKY_FRACTION) -> dict:
    """Fold with R interpolated log-log between nodes (linear where an end is 0).
    {organ: {q: dose}}. Removes the piecewise-constant bin error at range thresholds."""
    res = {}
    for o, Rq in point["R"].items():
        res[o] = {}
        for q, R in Rq.items():
            tot = 0.0
            for j, pts in enumerate(weights):
                x, y = R[j], R[j + 1]
                if x > 0 and y > 0:
                    lx, ly = math.log(x), math.log(y)
                    tot += sum(w * math.exp(lx + t * (ly - lx)) for t, w in pts)
                else:
                    tot += sum(w * (x + t * (y - x)) for t, w in pts)
            res[o][q] = sky * tot
    return res


def measured(point: dict, nodes: list, filled=None) -> tuple[dict, list]:
    """The point restricted to the nodes it actually measured (drops top-up nodes
    that were interpolated in E at this depth), so discretisation checks are not
    flattered by interpolated stand-ins."""
    filled = set(point.get("filled", point.get("filled_mev", [])) if filled is None else filled)
    keep = [j for j, e in enumerate(nodes) if e not in filled]
    sub = {k: {o: {q: [v[j] for j in keep] for q, v in Rq.items()}
               for o, Rq in point[k].items()} for k in ("R", "Rsem")}
    return sub, [nodes[j] for j in keep]


def thinned(point: dict, nodes: list) -> tuple[dict, list]:
    """Every-other-node kernel (keeps both ends) for the discretisation check."""
    keep = sorted(set(range(0, len(nodes), 2)) | {len(nodes) - 1})
    sub = {k: {o: {q: [v[j] for j in keep] for q, v in Rq.items()}
               for o, Rq in point[k].items()} for k in ("R", "Rsem")}
    return sub, [nodes[j] for j in keep]


def old_kernel_fold(event: str) -> dict:
    """Shipped one-wall kernel at its calibration dome, exactly as the GUI folds it."""
    from lunarsim import dosimetry
    from lunarsim.bridge import SPEScenario
    from lunarsim.spec import HabitatSpec, WallLayer
    meta = dosimetry._load_spe_kernel()["meta"]
    spec = HabitatSpec(name="spe_cal", shape=meta["cal_shape"],
                       inner_radius_cm=meta["cal_inner_radius_cm"],
                       walls=[WallLayer(m, t) for m, t in meta["cal_wall"]])
    sc = SPEScenario(name=event, event=event, fluence_cm2=0.0)
    return dosimetry.fold_spe_onewall(sc, spec)["shells"]


def below_cut_share(point: dict, event: str, nodes: list, cut_mev: float) -> dict:
    """{organ: {q: (dose_above_cut, share_below_cut)}} with bin fluence clipped at cut."""
    edges = [max(e, cut_mev) for e in bin_edges(nodes)]
    pb_hi = [_k2021_bins(event, [a, b])[0] if b > a else 0.0
             for a, b in zip(edges[:-1], edges[1:])]
    full, hi = fold(point, bin_fluence(event, nodes)), fold(point, pb_hi)
    return {o: {q: (hi[o][q][0], 1.0 - hi[o][q][0] / full[o][q][0] if full[o][q][0] else 0.0)
                for q in hi[o]} for o in hi}


def vs_aluminium(K: dict, event: str, walls) -> list:
    """Material kernel / shipped Al kernel at the same areal density, log-log fold
    (the production fold). Report only, not a gate. The bare point (0 g/cm2) is the
    same geometry in both, so its ratio must be 1 within MC: a free consistency check."""
    from lunarsim import dosimetry
    Al = json.loads(AL_DEST.read_text())
    ww = loglog_weights(event, K["meta"]["nodes_mev"])
    wa = loglog_weights(event, Al["meta"]["nodes_mev"])
    amax = Al["meta"]["depths_gcm2"][-1]
    rows = []
    print(f"  vs aluminium kernel at the same g/cm2 ({K['meta']['material']}/Al, "
          "log-log fold, report only):")
    for w in walls:
        if w > amax:
            continue
        m = dosimetry._spe_depth_interp(K, w, lambda p: fold_loglog(p, ww))
        a = dosimetry._spe_depth_interp(Al, w, lambda p: fold_loglog(p, wa))
        r = {o: {q: (m[o][q] / a[o][q] if a[o][q] else float("nan")) for q in ("D", "N")}
             for o in ("skin", "deep")}
        rows.append((w, r))
        print(f"    {w:6g} g/cm2  skin D {r['skin']['D']:.3f} N {r['skin']['N']:.3f}   "
              f"BFO D {r['deep']['D']:.3f} N {r['deep']['N']:.3f}")
    return rows


def report(path: Path | None = None, events=None, walls=None) -> dict:
    path = DEST if path is None else path
    from lunarsim import dosimetry
    K = json.loads(path.read_text())
    nodes = K["meta"]["nodes_mev"]
    ms = dosimetry._load_make_source()
    events = events or list(ms.SPE_EVENTS)
    grid = K["meta"]["depths_gcm2"]
    walls = walls or grid
    out = {}
    print(f"SPE depth kernel {path.name}: {len(grid)} depths, {len(nodes)} nodes "
          f"{nodes[0]:g}-{nodes[-1]:g} MeV, {K['H']['points'][0]['seeds']} seeds")
    print(f"provenance: {K['meta'].get('provenance')}")
    print(f"sky fraction {SKY_FRACTION:g} (beamed upper bound; GUI default 0.5); "
          "isotropic-2pi values are exactly half\n")
    for ev in events:
        pb = bin_fluence(ev, nodes)
        print(f"== {ev}: {ms.spe_spectrum_label(ev)}, phi(>30) "
              f"{ms.spe_integral_fluence(ev):.3g} /cm2, binned {sum(pb):.3g} /cm2")
        print(f"{'wall':>7} {'skin D':>9} {'skin N':>9} {'skin I':>9} {'BFO D':>9} "
              f"{'BFO N':>9} {'Q_N':>5} {'rel':>6} {'maxnode':>7} {'thin%':>7} "
              f"{'ll/bin':>7} {'thinLL%':>7}")
        print(f"{'g/cm2':>7} {'mGy':>9} {'mSv':>9} {'mSv':>9} {'mGy':>9} {'mSv':>9}")
        rows = []
        ww, wcache = loglog_weights(ev, nodes), {}

        def wts(ns):
            if tuple(ns) not in wcache:
                wcache[tuple(ns)] = loglog_weights(ev, ns)
            return wcache[tuple(ns)]

        for w in walls:
            pt = interp_point(K, w)
            f = fold(pt, pb)
            # discretisation check on this depth's MEASURED nodes only
            own, on = measured(pt, nodes)
            # rel and maxnode also come from measured nodes: an E-interpolated fill
            # is not an independent sample, so counting it shrinks both
            fo_N = fold(own, bin_fluence(ev, on))["deep"]["N"]
            fo = fo_N[0]
            sub, sn = thinned(own, on)
            ft = fold(sub, bin_fluence(ev, sn))
            sd, sN, sI, bd, bN = (f["skin"]["D"][0], f["skin"]["N"][0], f["skin"]["I"][0],
                                  f["deep"]["D"][0], f["deep"]["N"][0])
            rel = fo_N[1] / fo if fo else float("nan")
            thin = 100.0 * (ft["deep"]["N"][0] / fo - 1.0) if fo else float("nan")
            ll = fold_loglog(pt, ww)["deep"]["N"]
            llo = fold_loglog(own, wts(on))["deep"]["N"]
            llt = fold_loglog(sub, wts(sn))["deep"]["N"]
            thin_ll = 100.0 * (llt / llo - 1.0) if llo else float("nan")
            row = {"wall": w, "skin_D_mGy": 1e3 * sd, "skin_N_mSv": 1e3 * sN,
                   "skin_I_mSv": 1e3 * sI, "bfo_D_mGy": 1e3 * bd, "bfo_N_mSv": 1e3 * bN,
                   "bfo_rel": rel, "bfo_maxnode": fo_N[2], "thin_pct": thin,
                   "bfo_N_ll_mSv": 1e3 * ll, "thin_ll_pct": thin_ll}
            rows.append(row)
            print(f"{w:7g} {1e3*sd:9.4g} {1e3*sN:9.4g} {1e3*sI:9.4g} {1e3*bd:9.4g} "
                  f"{1e3*bN:9.4g} {(bN/bd if bd else 0):5.2f} {rel:6.3f} "
                  f"{row['bfo_maxnode']:7.2f} {thin:+7.1f} "
                  f"{(ll / bN if bN else float('nan')):7.3f} {thin_ll:+7.1f}")
        if (K["meta"].get("material", "aluminium") != "aluminium" and AL_DEST.exists()
                and K["meta"].get("phantom", {}).get("name", DEFAULT_PHANTOM)
                == DEFAULT_PHANTOM):
            vs_aluminium(K, ev, walls)
        old = old_kernel_fold(ev)
        if grid[0] <= 147.5 <= grid[-1]:
            new = dosimetry._spe_depth_interp(K, 147.5, lambda p: fold(p, pb))
            print("  vs legacy one-wall kernel (King spectrum) @147.5 g/cm2 (report only, not a gate):")
            for o, lab in (("skin", "skin"), ("deep", "BFO ")):
                for q in ("D", "N"):
                    a, b = new[o][q][0], old[o][q][0]
                    r = f"{a/b:.3f}" if b else "n/a"
                    print(f"    {lab} {q}: new {1e3*a:.4g}  old {1e3*b:.4g}  "
                          f"new/old {r}  (isotropic-2pi {0.5*a/b if b else float('nan'):.3f})")
            cut = dosimetry._load_spe_kernel()["meta"]["nodes_mev"][0]
            dec = below_cut_share(interp_point(K, 147.5), ev, nodes, cut)
            print(f"  decomposition: protons below the old kernel's first node ({cut:g} MeV)")
            for o, lab in (("skin", "skin"), ("deep", "BFO ")):
                for q in ("D", "N"):
                    hi, share = dec[o][q]
                    b = old[o][q][0]
                    print(f"    {lab} {q}: share from <{cut:g} MeV {share:6.1%}   "
                          f"new(>={cut:g})/old {hi / b if b else float('nan'):.3f}")
        flags = [r["wall"] for r in rows if r["bfo_maxnode"] > 0.5 or abs(r["thin_pct"]) > 5]
        if flags:
            print(f"  CHECK (bin fold): one node >50% of BFO N, or thinning >5%, at {flags} g/cm2")
        flags = [r["wall"] for r in rows if abs(r["thin_ll_pct"]) > 5]
        print(f"  CHECK (log-log fold): thinning >5% at {flags} g/cm2"
              + (" -> node grid too coarse there" if flags else " -> none, node grid adequate"))
        print()
        out[ev] = rows
    return out


# --------------------------------------------------------------------------
# top-up: refine the node grid where the thinning check says the error lives
# --------------------------------------------------------------------------
# The 31-node grid is too coarse at each depth's range threshold, where R(E) jumps
# ~100x inside one node interval. The top-up inserts nodes only there, measured at
# the same depth, illumination and seeds convention, and merges them into the
# kernel JSON. Choosing WHERE is internal (node-thinning sensitivity), so no
# external dose enters: target-blind.
TOPUP_MIN_SHARE = 0.01    # refine a thinned interval whose log-log contribution moves
                          # by > 1% of the fold total (any event / organ / D or N)
TOPUP_SPLIT = 4           # each refined node interval -> 4 sub-intervals (3 new nodes)
TOPUP_NSIGMA = 2.0        # ... and by more than 2 sigma of its own MC noise (from Rsem)
TOPUP_QUANTS = ("D", "N")


def _ll_contrib(R: list, weights: list) -> list:
    """Per node-interval log-log fold contribution (linear where an end is 0)."""
    out = []
    for j, pts in enumerate(weights):
        x, y = R[j], R[j + 1]
        if x > 0 and y > 0:
            lx, ly = math.log(x), math.log(y)
            out.append(sum(w * math.exp(lx + t * (ly - lx)) for t, w in pts))
        else:
            out.append(sum(w * (x + t * (y - x)) for t, w in pts))
    return out


def _thin_keep(n: int) -> list:
    return sorted(set(range(0, n, 2)) | {n - 1})


def refine_intervals(point: dict, nodes: list, events: list, weights: dict,
                     min_share: float = TOPUP_MIN_SHARE) -> list:
    """Indices j of node intervals [nodes[j], nodes[j+1]] to refine at one depth.

    The every-other-node fold merges intervals pairwise; where one merged interval's
    contribution differs from the sum of its two full-grid intervals by more than
    min_share of that fold's total AND by more than TOPUP_NSIGMA times its MC noise
    (propagated from Rsem), both full intervals are flagged. Noise-only differences
    (sub-threshold nodes deep in the wall) call for more seeds, not more nodes.
    weights = {(event, 'full'|'thin'): loglog_weights(...)}."""
    keep = _thin_keep(len(nodes))
    flag = set()

    def diffs(R, wf, wt):
        cf = _ll_contrib(R, wf)
        ct = _ll_contrib([R[j] for j in keep], wt)
        return [ct[k] - sum(cf[keep[k]:keep[k + 1]]) for k in range(len(keep) - 1)], sum(cf)

    for ev in events:
        wf, wt = weights[(ev, "full")], weights[(ev, "thin")]
        for o, Rq in point["R"].items():
            for q in TOPUP_QUANTS:
                R, S = Rq[q], point["Rsem"][o][q]
                d0, tot = diffs(R, wf, wt)
                if tot <= 0:
                    continue
                # noise on each pair's difference: move each node by its SEM,
                # add the responses in quadrature (nodes are independent runs)
                var = [0.0] * len(d0)
                for j, s in enumerate(S):
                    if s <= 0:
                        continue
                    Rj = list(R)
                    Rj[j] += s
                    dj, _ = diffs(Rj, wf, wt)
                    for k in range(len(d0)):
                        var[k] += (dj[k] - d0[k]) ** 2
                for k, d in enumerate(d0):
                    if abs(d) > min_share * tot and abs(d) > TOPUP_NSIGMA * math.sqrt(var[k]):
                        flag.update(range(keep[k], keep[k + 1]))
    return sorted(flag)


def variance_nodes(point: dict, nodes: list, events: list, weights: dict,
                   frac: float, organs=("skin", "deep"), quant: str = "N") -> list:
    """Measured node energies that together carry `frac` of the MC variance of the
    log-log fold (per event x organ, quantity `quant`), unioned.

    Each node's variance share is (d fold / d R_j * Rsem_j)^2, the same linear
    propagation _ll_contrib / dosimetry._spe_fold_loglog use. Choosing re-seeds by
    the kernel's own noise is internal, so no external dose enters: target-blind.
    weights = {(event, 'full'): loglog_weights(event, nodes)}."""
    pick = set()
    for ev in events:
        W = weights[(ev, "full")]
        for o in organs:
            R, S = point["R"][o][quant], point["Rsem"][o][quant]
            c = [0.0] * len(R)
            for j, pts in enumerate(W):
                x, y = R[j], R[j + 1]
                for t, w in pts:
                    if x > 0 and y > 0:
                        v = w * math.exp(math.log(x) + t * (math.log(y) - math.log(x)))
                        c[j] += v * (1 - t) / x
                        c[j + 1] += v * t / y
                    else:
                        c[j] += w * (1 - t)
                        c[j + 1] += w * t
            var = [(cj * sj) ** 2 for cj, sj in zip(c, S)]
            tot = sum(var)
            if tot <= 0:
                continue
            cum = 0.0
            for j in sorted(range(len(var)), key=lambda j: -var[j]):
                pick.add(nodes[j])
                cum += var[j]
                if cum >= frac * tot:
                    break
    return sorted(pick)


def split_interval(a: float, b: float, split: int = TOPUP_SPLIT) -> list:
    """Interior log-spaced nodes of [a, b], 4 significant figures."""
    return [float(f"{a * (b / a) ** (k / split):.4g}") for k in range(1, split)]


def _point_seed_ranges(p: dict, n_nodes: int) -> list:
    """Per-node list of [first, last] seed ranges (base JSON: 1..seeds)."""
    return p.get("seed_ranges") or [[[1, p["seeds"]]] for _ in range(n_nodes)]


def topup_plan(K: dict, events=None, min_share: float = TOPUP_MIN_SHARE,
               split: int = TOPUP_SPLIT, reseed_depths=(), reseed_band=(100.0, 500.0),
               reseed_seeds: int = 0, seeds: int = SEEDS, depths=None,
               reseed_var_frac: float = 0.0, reseed_events=None) -> dict:
    """{wall: [(energy_mev, first_seed, n_seeds), ...]} for the top-up batch.

    New nodes (inside flagged intervals) get seeds 1..seeds. Optional re-seeding of
    EXISTING nodes in reseed_band at reseed_depths gets reseed_seeds more seeds,
    numbered after the highest seed already in the kernel (no overlap, so they pool
    as independent samples). With reseed_var_frac > 0 the re-seeded nodes are instead
    those carrying that fraction of the fold's MC variance for reseed_events
    (variance_nodes; reseed_band is then ignored)."""
    from lunarsim import dosimetry
    nodes = K["meta"]["nodes_mev"]
    events = events or list(dosimetry._load_make_source().SPE_EVENTS)
    cache = {}

    def weights_for(ns):
        key = tuple(ns)
        if key not in cache:
            keep = _thin_keep(len(ns))
            cache[key] = {}
            for ev in events:
                cache[key][(ev, "full")] = loglog_weights(ev, ns)
                cache[key][(ev, "thin")] = loglog_weights(ev, [ns[j] for j in keep])
        return cache[key]

    plan = {}
    for p in sorted(K["H"]["points"], key=lambda p: p["wall_gcm2"]):
        w = p["wall_gcm2"]
        if depths is not None and w not in [float(d) for d in depths]:
            continue
        # plan on this depth's measured nodes (a merged kernel also holds nodes
        # interpolated in E here; refining or re-seeding those is meaningless)
        own, on = measured(p, nodes)
        have = set(on)
        new = []
        for j in refine_intervals(own, on, events, weights_for(on), min_share):
            new += [e for e in split_interval(on[j], on[j + 1], split) if e not in have]
        runs = [(e, 1, seeds) for e in sorted(set(new))]
        if reseed_seeds and w in [float(d) for d in reseed_depths]:
            ranges = _point_seed_ranges(p, len(nodes))
            if reseed_var_frac > 0:
                evs = list(reseed_events or events)
                want = set(variance_nodes(
                    own, on, evs, {(ev, "full"): loglog_weights(ev, on) for ev in evs},
                    reseed_var_frac))
            else:
                want = {e for e in have if reseed_band[0] <= e <= reseed_band[1]}
            for j, e in enumerate(nodes):
                if e in have and e in want:
                    first = max(r[1] for r in ranges[j]) + 1
                    runs.append((e, first, reseed_seeds))
        if runs:
            plan[w] = sorted(runs)
    return plan


def adddepths_plan(K: dict, depths, seeds: int = SEEDS, threshold: bool = True,
                   split: int = THRESH_SPLIT, extend: bool = False) -> dict:
    """{wall: [(E, 1, seeds), ...]} measuring NEW depths with the same recipe as every
    base depth: the 31 base nodes plus that depth's CSDA threshold nodes. Union nodes
    measured only at other depths are filled in E by topup_merge, as for any depth.
    extend=True: the new depths sit ABOVE the grid (a deeper end point), not inside."""
    have = {float(p["wall_gcm2"]) for p in K["H"]["points"]}
    lo, hi = min(have), max(have)
    plan = {}
    for d in sorted(float(x) for x in depths):
        if d in have:
            raise SystemExit(f"depth {d:g} g/cm2 is already in the kernel")
        if extend:
            if d <= hi:
                raise SystemExit(f"--extend depth {d:g} g/cm2 is not above the kernel "
                                 f"grid {lo:g}-{hi:g}")
            shell_outer_cm(d)                     # geometry must be buildable
        elif not lo < d < hi:
            raise SystemExit(f"depth {d:g} g/cm2 outside the kernel grid {lo:g}-{hi:g}: "
                             "a new depth must sit between measured depths (or --extend)")
        nodes = set(NODES_MEV)
        if threshold:
            nodes |= {e for e, _, _ in threshold_plan([d], NODES_MEV, seeds, split).get(d, [])}
        plan[d] = [(e, 1, seeds) for e in sorted(nodes)]
    return plan


def topup_run_name(wall_gcm2: float, energy_mev: float, seed: int) -> str:
    return f"spe_{MATERIAL}{PHANTOM_TAG}_w{wall_gcm2:g}_e{energy_mev:g}_s{seed}"


def topup_emit(out: Path, base: Path, plan: dict, threads: int = 1,
               hist0: int | None = None, new_depths=()) -> int:
    """hist0 given -> the base JSON need not exist yet (threshold batch emitted with
    the base batch); topup_merge still checks hist0/spot_margin against it.
    new_depths: depths this batch ADDS to the kernel (adddepths); topup_merge only
    creates a depth that the manifest declares here."""
    K = (json.loads(base.read_text()) if hist0 is None else
         {"meta": {"hist0": hist0, "spot_margin": SPOT_MARGIN,
                   "phantom": {"name": PHANTOM}}})
    hist0 = K["meta"]["hist0"]
    if K["meta"].get("phantom", {}).get("name", DEFAULT_PHANTOM) != PHANTOM:
        raise SystemExit(f"{base}: kernel phantom differs from --phantom {PHANTOM}")
    if K["meta"].get("spot_margin") != SPOT_MARGIN:
        raise SystemExit(f"{base}: spot_margin {K['meta'].get('spot_margin')} != "
                         f"{SPOT_MARGIN}; top-up would not match the base illumination")
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    man = {"kind": "topup", "base": str(base), "material": MATERIAL, "phantom": PHANTOM,
           "hist0": hist0,
           "new_depths": sorted(float(d) for d in new_depths),
           "spot_margin": SPOT_MARGIN, "physics": config.PHYSICS, "threads": threads,
           "points": [{"wall_gcm2": float(w), "beam_spot_cm": spot_cm(w),
                       "histories": histories(w, hist0), "phi_ff_cm2": phi_ff(w, hist0),
                       **({"beam_radius_cm": beam_radius_cm(w)}
                          if beam_radius_cm(w) != config.BEAM_RADIUS_CM else {})}
                      for w in sorted(plan)],
           "runs": []}
    for w in sorted(plan):
        for e, first, n in plan[w]:
            for seed in range(first, first + n):
                rn = topup_run_name(w, e, seed)
                (runs / rn).mkdir(exist_ok=True)
                (runs / rn / "run.txt").write_text(
                    build_param_file(w, e, seed, threads, hist0))
                man["runs"].append({"name": rn, "wall_gcm2": float(w),
                                    "energy_mev": float(e), "seed": seed})
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    generate._write_runner(out)
    return len(man["runs"])


def print_plan(plan: dict, K: dict) -> None:
    nodes = K["meta"]["nodes_mev"]
    tot = 0
    for w in sorted(plan):
        new = [e for e, f, n in plan[w] if e not in nodes]
        old = [e for e, f, n in plan[w] if e in nodes]
        nr = sum(n for _, _, n in plan[w])
        tot += nr
        line = f"  {w:6g} g/cm2  {len(new):2d} new nodes"
        if new:
            line += f" {min(new):g}-{max(new):g} MeV"
        if old:
            line += f", {len(old)} re-seeded"
        print(line + f"  ({nr} runs)")
    print(f"  total {tot} runs")


def _pool(m1, s1, n1, m2, s2, n2):
    """Pool two independent sample sets given mean, SEM and size -> (mean, SEM)."""
    n = n1 + n2
    m = (n1 * m1 + n2 * m2) / n
    v1, v2 = (s1 * s1 * n1, s2 * s2 * n2)            # sample variances
    var = ((n1 - 1) * v1 + (n2 - 1) * v2 + n1 * (m1 - m) ** 2 + n2 * (m2 - m) ** 2) / (n - 1)
    return m, math.sqrt(var / n)


def _interp_e(nodes: list, R: list, e: float) -> float:
    """Log-log in E between this depth's measured nodes (linear where an end is 0)."""
    j = max(i for i in range(len(nodes) - 1) if nodes[i] <= e)
    t = math.log(e / nodes[j]) / math.log(nodes[j + 1] / nodes[j])
    x, y = R[j], R[j + 1]
    if x > 0 and y > 0:
        return math.exp((1 - t) * math.log(x) + t * math.log(y))
    return (1 - t) * x + t * y


def topup_merge(base: Path, out: Path, dest: Path) -> dict:
    """Merge a finished top-up batch into the kernel JSON.

    Same energy at the same depth -> pooled with the base samples (refuses
    overlapping seed numbers). New energy -> inserted. The node grid becomes the
    union over depths; a depth that did not measure a union node gets it by log-log
    interpolation in E of its OWN measured nodes, and is listed in 'filled_mev'
    (these sit away from that depth's threshold, where R(E) is smooth)."""
    K = json.loads(base.read_text())
    man = json.loads((out / "manifest.json").read_text())
    if man.get("kind") != "topup" or man.get("material") != MATERIAL:
        raise SystemExit(f"{out}: not an {MATERIAL} top-up batch")
    if (man.get("phantom", DEFAULT_PHANTOM) != PHANTOM
            or K["meta"].get("phantom", {}).get("name", DEFAULT_PHANTOM) != PHANTOM):
        raise SystemExit(f"{out} / {base}: phantom differs from --phantom {PHANTOM}")
    if man["hist0"] != K["meta"]["hist0"] or man["spot_margin"] != K["meta"]["spot_margin"]:
        raise SystemExit(f"{out}: hist0/spot_margin differ from {base}")
    if man["physics"] != K["meta"]["physics"]:
        raise SystemExit(f"{out}: physics {man['physics']!r} != {K['meta']['physics']!r}")
    organ0 = SHELLS[0][0]
    miss = [r["name"] for r in man["runs"]
            if not all((out / "runs" / r["name"] / f"{csv_name(organ0, q)}.csv").exists()
                       for q in QUANTS)]
    if miss:
        raise SystemExit(f"{out}: {len(miss)} runs have no output, e.g. {miss[:3]}")
    organs = [s[0] for s in SHELLS]
    phi = {p["wall_gcm2"]: p["phi_ff_cm2"] for p in man["points"]}
    groups = {}                                       # (wall, E) -> [seeds]
    for r in man["runs"]:
        groups.setdefault((r["wall_gcm2"], r["energy_mev"]), []).append(r["seed"])
    old_nodes = K["meta"]["nodes_mev"]
    pts = {p["wall_gcm2"]: p for p in K["H"]["points"]}
    # per depth: measured {E: (R, S, n, ranges)} starting from the base
    meas = {}
    for w, p in pts.items():
        held = set(p.get("filled_mev", []))
        ranges = _point_seed_ranges(p, len(old_nodes))
        nseed = p.get("node_seeds") or [p["seeds"]] * len(old_nodes)
        meas[w] = {e: ({o: {q: p["R"][o][q][j] for q in QUANTS} for o in organs},
                       {o: {q: p["Rsem"][o][q][j] for q in QUANTS} for o in organs},
                       nseed[j], ranges[j])
                   for j, e in enumerate(old_nodes) if e not in held}
    new_depths = set(man.get("new_depths", []))
    for w in sorted(new_depths):
        if w in pts:
            raise SystemExit(f"{out}: adds depth {w:g}, already in {base}")
        pts[w] = next({k: v for k, v in p.items()} for p in man["points"]
                      if p["wall_gcm2"] == w)
        meas[w] = {}
    for (w, e), seeds in sorted(groups.items()):
        if w not in meas:
            raise SystemExit(f"top-up depth {w:g} is not in the base kernel")
        R, S = {}, {}
        for o in organs:
            R[o], S[o] = {}, {}
            for q in QUANTS:
                vals = []
                for s in seeds:
                    f = out / "runs" / topup_run_name(w, e, s) / f"{csv_name(o, q)}.csv"
                    v = generate._read_scalar_csv(f)
                    if v is None:
                        raise SystemExit(f"unreadable scorer output {f}")
                    vals.append(v / phi[w])
                R[o][q] = statistics.fmean(vals)
                S[o][q] = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        n2, rng2 = len(seeds), [min(seeds), max(seeds)]
        if max(seeds) - min(seeds) + 1 != n2:
            raise SystemExit(f"top-up seeds at {w:g}/{e:g} MeV are not contiguous: {seeds}")
        if e in meas[w]:
            R1, S1, n1, rng1 = meas[w][e]
            if any(a <= rng2[1] and rng2[0] <= b for a, b in rng1):
                raise SystemExit(f"seed overlap at {w:g} g/cm2 {e:g} MeV: "
                                 f"base {rng1} vs top-up {rng2}")
            for o in organs:
                for q in QUANTS:
                    R[o][q], S[o][q] = _pool(R1[o][q], S1[o][q], n1, R[o][q], S[o][q], n2)
            meas[w][e] = (R, S, n1 + n2, rng1 + [rng2])
        else:
            meas[w][e] = (R, S, n2, [rng2])
    union = sorted({e for m in meas.values() for e in m})
    points = []
    for w in sorted(meas):
        m = meas[w]
        own = sorted(m)
        if own[0] > union[0] or own[-1] < union[-1]:
            raise SystemExit(f"depth {w:g}: measured nodes do not span the union grid")
        R = {o: {q: [] for q in QUANTS} for o in organs}
        S = {o: {q: [] for q in QUANTS} for o in organs}
        filled, nseed, ranges = [], [], []
        for e in union:
            if e in m:
                r, s, n, rg = m[e]
                for o in organs:
                    for q in QUANTS:
                        R[o][q].append(r[o][q])
                        S[o][q].append(s[o][q])
            else:
                filled.append(e)
                n, rg = 0, []
                for o in organs:
                    for q in QUANTS:
                        R[o][q].append(_interp_e(own, [m[x][0][o][q] for x in own], e))
                        S[o][q].append(_interp_e(own, [m[x][1][o][q] for x in own], e))
            nseed.append(n)
            ranges.append(rg)
        base_pt = {k: v for k, v in pts[w].items()
                   if k not in ("R", "Rsem", "filled_mev", "node_seeds", "seed_ranges")}
        measured = [n for n in nseed if n]
        if w in new_depths:
            base_pt["added_by"] = str(out)
        points.append({**base_pt, "seeds": min(measured), "R": R, "Rsem": S,
                       "node_seeds": nseed, "seed_ranges": ranges, "filled_mev": filled})
    K["meta"]["nodes_mev"] = union
    K["meta"]["depths_gcm2"] = sorted(meas)
    K["meta"].setdefault("topups", []).append(
        {"batch": str(out), "runs": len(man["runs"]), "new_depths": sorted(new_depths),
         "new_nodes": sorted({e for (w, e) in groups if e not in old_nodes}),
         "provenance": generate._provenance()})
    K["H"]["points"] = points
    dest.write_text(json.dumps(K, indent=2))
    nf = sum(len(p["filled_mev"]) for p in points)
    print(f"merged {len(man['runs'])} top-up runs ({len(groups)} depth/energy cells) -> "
          f"{dest}: {len(union)} nodes, {nf} depth/node cells interpolated in E")
    return K


# --------------------------------------------------------------------------
# phantom comparison (report only, not a gate)
# --------------------------------------------------------------------------
def phantom_info(depths=None, seeds: int = SEEDS) -> dict:
    """Print the phantom's shells, mean shielding, ICRP organ placement and the
    batch size and illumination at each depth. Nothing runs."""
    depths = DEPTHS_GCM2 if depths is None else depths
    print(f"phantom {PHANTOM}: water sphere R = {PHANTOM_R_CM:g} cm, {MATERIAL} wall")
    print(f"  {'shell':8s} {'r cm':>11s} {'depth cm':>11s} {'xbar':>6s} {'w':>7s}")
    w = dict(phantom_organs())
    for n, a, b in SHELLS:
        print(f"  {n:8s} {a:5.1f}-{b:<5.1f} {PHANTOM_R_CM - b:5.1f}-{PHANTOM_R_CM - a:<5.1f} "
              f"{xbar_shell(a, b, PHANTOM_R_CM):6.2f} {w.get(n, 0.0):7.4f}")
    xs = {n: xbar_shell(a, b, PHANTOM_R_CM) for n, a, b in SHELLS}
    print(f"  wT-weighted mean shielding: phantom {sum(w[n] * xs[n] for n in w):.2f} g/cm2, "
          f"ICRP-110 organs {sum(v[0] * 0.5 * (v[1] + v[2]) for v in ICRP_ORGANS.values()) / sum(v[0] for v in ICRP_ORGANS.values()):.2f}")
    if PHANTOM != DEFAULT_PHANTOM:
        print("  organ placement (nearest mean shielding):")
        for o, (sh, wt, x, xsh) in sorted(organ_assignment().items(), key=lambda t: t[1][2]):
            print(f"    {o:12s} wT {wt:.2f}  ICRP {x:5.2f} -> {sh:8s} ({xsh:5.2f})")
    n_base = len(depths) * len(NODES_MEV) * seeds
    n_thr = sum(n for d in depths for _, _, n in threshold_plan([d], NODES_MEV, seeds).get(float(d), []))
    print(f"  base batch {n_base} runs ({len(depths)} depths x {len(NODES_MEV)} nodes x "
          f"{seeds} seeds) + threshold batch {n_thr} runs")
    for d in depths:
        print(f"    {d:6g} g/cm2  R_out {shell_outer_cm(d):6.2f} cm  spot {spot_cm(d):5g} cm  "
              f"hist {histories(d):4d}/beam")
    return {"base": n_base, "threshold": n_thr}


def _fold_E(K: dict, ev: str, wall: float) -> dict:
    """Production log-log fold (sky 1) of one kernel at one wall: per-shell
    {q: (dose, sem)} plus 'E' = sum_w w * N over the kernel's own meta organs."""
    from lunarsim import dosimetry
    wts = dosimetry._spe_loglog_weights(ev, None, None, tuple(K["meta"]["nodes_mev"]),
                                        model="k2021")
    organs = K["meta"]["organs"]

    def f(p):
        return {sh: {q: dosimetry._spe_fold_loglog(p["R"][sh][q], p["Rsem"][sh][q], wts)
                     for q in ("D", "N")} for sh, _w in organs}

    sh = dosimetry._spe_depth_interp(K, wall, f)
    sh["E"] = (sum(w * sh[o]["N"][0] for o, w in organs),
               math.sqrt(sum((w * sh[o]["N"][1]) ** 2 for o, w in organs)))
    return sh


def compare_phantoms(cand: Path, base: Path, events=None, walls=None) -> dict:
    """Candidate (e.g. r20) vs production (r15) kernel at equal wall g/cm2, both
    folded exactly as dosimetry.fold_spe does (K2021, log-log, fold-then-PCHIP).
    E = NASA-Q organ-weighted dose equivalent with each kernel's own organ weights.
    'pred' = the laptop reweight factor headline_context.spe_organ_depth_factor, i.e.
    what the (now retired) advisory caveat claimed; the 2026-12-08 r20 run refuted
    it (E ratio 0.84-1.10 vs pred 0.33-0.36). skin and BFO (mid D) keep the
    same depth in both phantoms, so their ratios should sit near 1 (curvature and
    in-scatter only). Report only; nothing here is a gate or a fit."""
    from lunarsim import dosimetry, headline_context as hc
    Kc, Kb = json.loads(cand.read_text()), json.loads(base.read_text())
    mat = Kc["meta"].get("material", "aluminium")
    if Kb["meta"].get("material", "aluminium") != mat:
        raise SystemExit(f"material differs: {mat} vs {Kb['meta'].get('material')}")
    ms = dosimetry._load_make_source()
    events = events or list(ms.SPE_EVENTS)
    gc, gb = Kc["meta"]["depths_gcm2"], Kb["meta"]["depths_gcm2"]
    lo, hi = max(gc[0], gb[0]), min(gc[-1], gb[-1])
    walls = [w for w in (walls or sorted(set(gc) | set(gb))) if lo <= w <= hi]
    pc = Kc["meta"].get("phantom", {}).get("name", DEFAULT_PHANTOM)
    pb = Kb["meta"].get("phantom", {}).get("name", DEFAULT_PHANTOM)
    print(f"phantom comparison {cand.name} ({pc}) / {base.name} ({pb}), {mat}, "
          "production fold, sky 1 (cancels in ratios)")
    print("ratio = candidate / production; +- = 1 sigma MC of the ratio")
    out = {}

    def r(a, b):
        if not (a[0] and b[0]):
            return float("nan"), float("nan")
        q = a[0] / b[0]
        return q, q * math.hypot(a[1] / a[0], b[1] / b[0])

    for ev in events:
        print(f"\n== {ev}")
        print(f"{'wall':>7} {'E_N':>15} {'pred':>6} {'E/pred':>7} {'skin D':>13} "
              f"{'BFO mid D':>13} {'deep N':>13} {'E_N cand mSv':>13}")
        rows = []
        for w in walls:
            c, b = _fold_E(Kc, ev, w), _fold_E(Kb, ev, w)
            rE, sE = r(c["E"], b["E"])
            pred = hc.spe_organ_depth_factor(w, ev, mat) if w > 0 else None
            rs = r(c["skin"]["D"], b["skin"]["D"])
            rm = r(c["mid"]["D"], b["mid"]["D"])
            rd = r(c["deep"]["N"], b["deep"]["N"])
            rows.append({"wall": w, "E_ratio": rE, "E_sem": sE, "pred": pred,
                         "skin_D": rs, "mid_D": rm, "deep_N": rd,
                         "E_cand_mSv": 1e3 * c["E"][0], "E_base_mSv": 1e3 * b["E"][0]})
            ps = f"{pred:6.3f}" if pred else "   n/a"
            ep = f"{rE / pred:7.3f}" if pred else "    n/a"
            print(f"{w:7g} {rE:7.3f}+-{sE:5.3f} {ps} {ep} {rs[0]:6.3f}+-{rs[1]:5.3f} "
                  f"{rm[0]:6.3f}+-{rm[1]:5.3f} {rd[0]:6.3f}+-{rd[1]:5.3f} "
                  f"{1e3 * c['E'][0]:13.4g}")
        out[ev] = rows
    print("\nread: E/pred ~1 confirms the advisory reweight; skin D and BFO near 1 "
          "mean the depth-defined headlines do not depend on phantom size.")
    return out


def main(argv=None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--material", default="aluminium", choices=sorted(MATERIAL_SETUP))
    pre.add_argument("--phantom", default=DEFAULT_PHANTOM, choices=sorted(PHANTOM_SETUP),
                     help="water phantom: r15 production, r20 ICRP-organ-depth candidate")
    known, _ = pre.parse_known_args(argv)
    set_material(known.material)
    set_phantom(known.phantom)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], parents=[pre],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ph = sub.add_parser("threshold", help="extra nodes around each depth's range "
                        "threshold (CSDA), emitted as a top-up batch beside the base")
    ph.add_argument("--out", type=Path)
    ph.add_argument("--depths", type=float, nargs="+", default=DEPTHS_GCM2)
    ph.add_argument("--seeds", type=int, default=SEEDS)
    ph.add_argument("--hist0", type=int, default=HIST0)
    ph.add_argument("--split", type=int, default=THRESH_SPLIT)
    ph.add_argument("--threads", type=int, default=1)
    ph.add_argument("--dry-run", action="store_true")
    pe = sub.add_parser("emit")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--depths", type=float, nargs="+", default=DEPTHS_GCM2)
    pe.add_argument("--seeds", type=int, default=SEEDS)
    pe.add_argument("--hist0", type=int, default=HIST0)
    pe.add_argument("--threads", type=int, default=1)
    pc = sub.add_parser("collect")
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--dest", type=Path, default=DEST)
    pr = sub.add_parser("report")
    pr.add_argument("--kernel", type=Path, default=DEST)
    pr.add_argument("--events", nargs="+")
    pr.add_argument("--walls", type=float, nargs="+")
    pt = sub.add_parser("topup", help="emit dense nodes where node-thinning moves the fold")
    pt.add_argument("--base", type=Path, default=DEST)
    pt.add_argument("--out", type=Path)
    pt.add_argument("--seeds", type=int, default=SEEDS)
    pt.add_argument("--depths", type=float, nargs="+",
                    help="only plan these kernel depths (default: all)")
    pt.add_argument("--split", type=int, default=TOPUP_SPLIT)
    pt.add_argument("--min-share", type=float, default=TOPUP_MIN_SHARE)
    pt.add_argument("--reseed-depths", type=float, nargs="+", default=())
    pt.add_argument("--reseed-band", type=float, nargs=2, default=(100.0, 500.0))
    pt.add_argument("--reseed-seeds", type=int, default=0)
    pt.add_argument("--reseed-var-frac", type=float, default=0.0,
                    help="re-seed the nodes carrying this fraction of the fold's MC "
                         "variance (replaces --reseed-band)")
    pt.add_argument("--reseed-events", nargs="+")
    pt.add_argument("--threads", type=int, default=1)
    pt.add_argument("--dry-run", action="store_true")
    pa = sub.add_parser("adddepths", help="measure new depths inside the grid (base "
                        "nodes + CSDA threshold nodes), merged like a top-up")
    pa.add_argument("--base", type=Path, default=DEST)
    pa.add_argument("--out", type=Path)
    pa.add_argument("--depths", type=float, nargs="+",
                    help="default: this material's add_depths (extend_depths with --extend)")
    pa.add_argument("--extend", action="store_true",
                    help="depths above the grid (a deeper end point), not inside it")
    pa.add_argument("--seeds", type=int, default=SEEDS)
    pa.add_argument("--no-threshold", action="store_true")
    pa.add_argument("--threads", type=int, default=1)
    pa.add_argument("--dry-run", action="store_true")
    pi = sub.add_parser("phantom-info", help="print shells, organ placement and batch size")
    pi.add_argument("--depths", type=float, nargs="+", default=DEPTHS_GCM2)
    pi.add_argument("--seeds", type=int, default=SEEDS)
    pp = sub.add_parser("compare", help="candidate-phantom kernel vs production kernel")
    pp.add_argument("--kernel", type=Path, default=DEST)
    pp.add_argument("--base", type=Path, default=MATERIAL_SETUP[MATERIAL]["shipped"])
    pp.add_argument("--events", nargs="+")
    pp.add_argument("--walls", type=float, nargs="+")
    pm = sub.add_parser("merge", help="fold a finished top-up batch into the kernel JSON")
    pm.add_argument("--base", type=Path, default=DEST)
    pm.add_argument("--out", type=Path, required=True)
    pm.add_argument("--dest", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "threshold":
        plan = threshold_plan(sorted(a.depths), NODES_MEV, a.seeds, a.split)
        for d in sorted(a.depths):
            lo, hi = threshold_window(d)
            print(f"  {d:6g} g/cm2 {MATERIAL}: threshold window {lo:7.1f}-{hi:7.1f} MeV")
        print_plan(plan, {"meta": {"nodes_mev": NODES_MEV}})
        if a.dry_run:
            return 0
        if a.out is None:
            ap.error("threshold needs --out (or --dry-run)")
        n = topup_emit(a.out, DEST, plan, a.threads, hist0=a.hist0)
        print(f"wrote {n} runs to {a.out}")
    elif a.cmd == "topup":
        K = json.loads(a.base.read_text())
        plan = topup_plan(K, min_share=a.min_share, split=a.split,
                          reseed_depths=a.reseed_depths, reseed_band=tuple(a.reseed_band),
                          reseed_seeds=a.reseed_seeds, seeds=a.seeds, depths=a.depths,
                          reseed_var_frac=a.reseed_var_frac, reseed_events=a.reseed_events)
        print_plan(plan, K)
        if a.dry_run:
            return 0
        if a.out is None:
            ap.error("topup needs --out (or --dry-run)")
        n = topup_emit(a.out, a.base, plan, a.threads)
        print(f"wrote {n} runs to {a.out}")
    elif a.cmd == "adddepths":
        key = "extend_depths" if a.extend else "add_depths"
        depths = a.depths or MATERIAL_SETUP[MATERIAL].get(key) or []
        if not depths:
            ap.error(f"no --depths given and {MATERIAL} has no {key}")
        K = json.loads(a.base.read_text())
        plan = adddepths_plan(K, depths, a.seeds, not a.no_threshold, extend=a.extend)
        for d in sorted(plan):
            es = [e for e, _, _ in plan[d]]
            print(f"  {d:6g} g/cm2  {len(es)} nodes ({len(NODES_MEV)} base + "
                  f"{len(es) - len(NODES_MEV)} threshold)  "
                  f"({sum(n for _, _, n in plan[d])} runs)  spot {spot_cm(d):g} cm, "
                  f"{histories(d, K['meta']['hist0'])} hist/beam, stand-off "
                  f"{beam_radius_cm(d):g} cm")
        print(f"  total {sum(n for d in plan for _, _, n in plan[d])} runs")
        if a.dry_run:
            return 0
        if a.out is None:
            ap.error("adddepths needs --out (or --dry-run)")
        n = topup_emit(a.out, a.base, plan, a.threads, new_depths=plan)
        print(f"wrote {n} runs to {a.out} (new depths {sorted(plan)})")
    elif a.cmd == "merge":
        topup_merge(a.base, a.out, a.dest or a.base)
    elif a.cmd == "emit":
        emit(a.out, sorted(a.depths), NODES_MEV, a.seeds, a.threads, a.hist0)
    elif a.cmd == "collect":
        collect(a.out, a.dest)
    elif a.cmd == "phantom-info":
        phantom_info(sorted(a.depths), a.seeds)
    elif a.cmd == "compare":
        compare_phantoms(a.kernel, a.base, a.events, a.walls)
    else:
        report(a.kernel, a.events, a.walls)
    return 0


if __name__ == "__main__":
    sys.exit(main())
