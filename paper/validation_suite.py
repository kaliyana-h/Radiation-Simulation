"""Validation rerun harness: every external benchmark on the CURRENT defaults,
in one stamped table.

Changes no physics: it only calls the production run / fold paths and compares
the numbers with POST-HOC references (never fit targets; CAL = 1.0, the geometric value, since 2026-12-19; was 0.94932).

Benchmarks (step = one resumable unit, one JSON each under the output dir)
-------------------------------------------------------------------------
fast (deterministic folds, seconds, laptop or PC):
  kernel     thin-wall GCR kernel: E @19 g/cm2 Al (gate side), D and Q-bar @50 vs
             OLTARIS lunar-surface TOTAL (0.296 mGy/d, <Q> 2.16); also the skin-shell
             and volume-mean sphere Q-bar for the kernel/flood like-target cross-check
  spe        Feb-1956 BFO in the 200 mm Al dome (r 2.5 m) by K2021 kernel fold
  phi_field  free-field proton-flux swing 400 -> 1100 MV (source wiring check)
  crater     <Q>(Al depth) re-fold of EXISTING let_harness runs (no new MC) vs
             CRaTER / arXiv 2511.09040; "not run" without --crater-dir
MC (PC, hours):
  phi54      3 m dome, 20 cm Al (54 g/cm2) at phi 400/650/1100 on the production
             GUI path: D, Q-bar vs OLTARIS; E; solar-min:max swing vs the free-space
             1.9-2.26x UPPER-bound band
  xcheck     (no new MC) kernel vs flood Q-bar on LIKE targets, from the kernel and
             phi54@400 steps: kernel sphere vs flood phantom (should agree), kernel
             skin shell vs flood skin lining (KNOWN: the kernel has no regolith albedo).
             Do NOT compare kernel organ-effective Q-bar with the flood lining: they
             are different targets (paper/qbar_breakdown.py, 2026-12-07)
  lnd        bare3m (0.5 cm Al, R 300, 300 um Si detector): Si charged dose vs LND
             10.2 +- 1.1 uGy/h, charged <Q> vs 4.3 +- 0.7 (Zhang 2020)
  buried     buried-habitat skin E at a subset of overhead depths (self-regression
             vs the 2026-11-26 series) + attenuation length between the end depths

Each row gets: tool value +- 1 sigma | reference | ratio or z | verdict | the
memory baseline (date) | drift vs that baseline. Verdict PASS/WARN/FAIL is the
external comparison; KNOWN marks a documented, explained offset (LND charged at
~0.82x, CRaTER deep undershoot) so a regression shows up in the DRIFT column, not
as a fresh red flag. "--against DIR" replaces the memory baselines by another
suite run.

Usage (repo root)
-----------------
  .venv/bin/python -m paper.validation_suite plan
  .venv/bin/python -m paper.validation_suite run --fast          # folds only
  .venv/bin/python -m paper.validation_suite run | tee runs/validation.log
  .venv/bin/python -m paper.validation_suite report runs/validation/<tag>
  .venv/bin/python -m paper.validation_suite report runs/validation/B --against runs/validation/A
A rerun of "run --out DIR" skips finished steps (--force to redo).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "paper"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_ROOT = _REPO / "runs" / "validation"
DATA_DIR = _REPO / "lunarsim" / "data"

# ---------------------------------------------------------------------------
# POST-HOC references (never fit targets)
# ---------------------------------------------------------------------------
OLTARIS_D_MGY_DAY = 0.296          # lunar-surface TOTAL, 54 g/cm2 Al
OLTARIS_QBAR = 2.16                # <Q> ~50 g/cm2
OLTARIS_BAND = (0.80, 1.25)        # anchor_crosscheck band
SWING_BAND = (1.9, 2.26)           # free-space 4pi @~50 g/cm2 Al; UPPER bound for 2pi
LND_CHARGED_SI = (10.2, 1.1)       # uGy/h Si, Zhang 2020
LND_QBAR_CHARGED = (4.3, 0.7)
CRATER_REFS = (                    # (depth g/cm2, <Q>, sigma or None, label)
    (0.0, 5.6, None, "arXiv 2511.09040 model (deep space)"),
    (20.0, 3.49, 0.26, "TGO @20 g/cm2"),
)
CRATER_BAND = (0.80, 1.25)
Z_PASS, Z_WARN = 2.0, 3.0

# ---------------------------------------------------------------------------
# Memory baselines (last PC/laptop numbers on record). (value, rel 1-sigma or None,
# date, note). Used only for the DRIFT column.
# ---------------------------------------------------------------------------
BASELINES = {
    "kernel.E19": (207.9, None, "2026-12-14", "kernel E@19 after regolith-floor promotion (176.5 pre-floor)"),
    "spe.feb_bfo": (39.2, None, "2026-12-08", "RBE1.5 x D 3-6 cm shell (was 44.1 deep NASA-H)"),
    "spe.feb_eff": (45.3, None, "2026-12-08", "NASA-Q effective, laptop fold"),
    "phi54.D400": (0.250, 0.03, "2026-12-02", "PC GUI 200 mm dome"),
    "phi54.Q400": (2.29, 0.03, "2026-12-02", "PC GUI 200 mm dome"),
    "phi54.E400": (207.9, 0.03, "2026-11-17", "phi sweep (plain beam)"),
    "phi54.E650": (159.6, 0.03, "2026-11-17", "phi sweep"),
    "phi54.E1100": (107.7, 0.03, "2026-11-17", "phi sweep"),
    "phi54.swing": (1.93, 0.02, "2026-11-17", "phi sweep"),
    "lnd.si_charged": (8.48, 0.03, "2026-11-26", "bare3m seed 0 (0.83x)"),
    "lnd.q_charged": (3.80, 0.03, "2026-11-26", "bare3m seed 0"),
    "crater.q0": (5.01, None, "2026-10-16", "per-element LET fold"),
    "crater.q20": (2.55, None, "2026-10-16", "per-element LET fold"),
}
BURIED_BASELINE = {              # 2026-11-26 buried_depth_series, skin E mSv/yr, 1 seed
    25.0: 162.7, 55.6: 145.7, 100.0: 128.1, 150.0: 108.9,
    193.7: 91.7, 300.0: 60.0, 500.0: 22.4}
BURIED_BASELINE_REL = 0.02
# 3-seed pool (seeds 0/1000/2000, 2026-11-26 / 12-10 / 12-11): mean and seed-to-seed
# sd (quoted single-run errors understate the scatter ~2-3x; seed 0 at 150 is a
# +4% high draw). Supersedes the seed-0 value where present; band = max(sd, 2%).
BURIED_SEEDS = {
    55.6: (145.7, 142.6, 145.5),
    150.0: (108.9, 102.5, 101.4),
    500.0: (22.4, 21.66, 22.73)}


def _buried_ref(g: float):
    """(value, rel, label) for depth g: 3-seed mean+sd if pooled, else seed 0."""
    if g in BURIED_SEEDS:
        v = BURIED_SEEDS[g]
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
        return m, max(sd / m, BURIED_BASELINE_REL), f"{len(v)}-seed mean"
    return BURIED_BASELINE[g], BURIED_BASELINE_REL, "buried_depth_series seed 0"
BURIED_DEFAULT = (55.6, 150.0, 500.0)

# Verdicts on an offset that is documented and explained (memory notes): reported
# as KNOWN-<verdict> so drift, not the old offset, is the signal.
KNOWN = {
    "lnd.si_charged": "documented low systematic, 4-run pooled 0.84x (2026-12-07; also 0.88x OLTARIS at depth)",
    "crater.q20": "documented mild deep <Q> undershoot (cross-code/geometry)",
    "phi54.D400": "documented ~0.85-0.89x OLTARIS absorbed",
    "xcheck.q_skin": ("kernel world has no regolith (no lunar albedo); flood lining H/He "
                      "Q is higher, neutron-lineage share of H 0.58 (qbar_breakdown v1, "
                      "2026-12-07: 0.878x at 50)"),
}
XCHECK_BAND = (0.90, 1.10)         # like-target kernel/flood Q-bar when no phantom sigma


# ---------------------------------------------------------------------------
# Rows and verdicts (pure)
# ---------------------------------------------------------------------------
@dataclass
class Row:
    key: str                     # baseline key, e.g. "phi54.E400"
    bench: str
    quantity: str
    value: Optional[float]
    sigma: Optional[float] = None       # absolute 1 sigma (None = deterministic/unknown)
    unit: str = ""
    ref: Optional[float] = None
    ref_sigma: Optional[float] = None
    band: Optional[tuple] = None        # ratio band (lo, hi) when no ref sigma
    soft: bool = False                  # band is an upper-bound guide: miss = WARN
    note: str = ""
    stamp: str = ""                     # git of the step that produced it
    verdict: str = ""
    compare: str = ""
    baseline: str = ""
    drift: str = ""
    extra: dict = field(default_factory=dict)


def judge(value, sigma, ref, ref_sigma=None, band=None, soft=False):
    """(verdict, comparison text) of a value against its reference.
    ref_sigma given -> z = (v - ref)/hypot(sigma, ref_sigma): PASS |z|<=2, WARN <=3,
    FAIL beyond. Else band on v/ref (with 2 sigma slack from the run's own error):
    inside PASS, outside FAIL (WARN if soft). No ref -> 'info'."""
    if value is None:
        return "NOT RUN", ""
    if ref is None:
        return "info", ""
    if ref_sigma is not None:
        s = math.hypot(sigma or 0.0, ref_sigma)
        z = (value - ref) / s if s > 0 else 0.0
        v = "PASS" if abs(z) <= Z_PASS else ("WARN" if abs(z) <= Z_WARN else "FAIL")
        return v, f"{value / ref:.3f}x  z {z:+.1f}"
    ratio = value / ref
    lo, hi = band or (1.0, 1.0)
    slack = 2.0 * (sigma or 0.0) / ref
    inside = (lo - slack) <= ratio <= (hi + slack)
    v = "PASS" if inside else ("WARN" if soft else "FAIL")
    return v, f"{ratio:.3f}x  [{lo:.3g}-{hi:.3g}]"


def drift(value, sigma, base, base_rel):
    """(flag, text) vs a baseline. With errors: |z| > 2 -> DRIFT. Deterministic
    folds (no errors either side): any change > 0.5% -> CHANGED."""
    if value is None or base is None:
        return "", ""
    d = value / base - 1.0
    rel_v = (sigma / value) if (sigma and value) else 0.0
    rel = math.hypot(rel_v, base_rel or 0.0)
    if rel > 0:
        z = d / rel
        return ("DRIFT" if abs(z) > Z_PASS else "stable"), f"{100 * d:+.1f}% (z {z:+.1f})"
    return ("CHANGED" if abs(d) > 0.005 else "same"), f"{100 * d:+.2f}%"


def finish(row: Row, baselines: dict) -> Row:
    v, c = judge(row.value, row.sigma, row.ref, row.ref_sigma, row.band, row.soft)
    if row.key in KNOWN and v in ("WARN", "FAIL"):
        v = "KNOWN-" + v
    row.verdict, row.compare = v, c
    b = baselines.get(row.key)
    if b:
        flag, txt = drift(row.value, row.sigma, b[0], b[1])
        row.baseline = f"{b[0]:.4g} ({b[2]})"
        row.drift = f"{flag} {txt}".strip()
    return row


# ---------------------------------------------------------------------------
# Row builders: raw step JSON -> rows (pure, unit-tested)
# ---------------------------------------------------------------------------
def rows_kernel(raw: dict) -> list:
    return [
        Row("kernel.E19", "kernel", "E @19 g/cm2 Al (gate side)", raw["E19"], unit="mSv/yr"),
        Row("kernel.D50", "kernel", "D @50 vs OLTARIS (54) TOTAL", raw["D50"], unit="mGy/d",
            ref=OLTARIS_D_MGY_DAY, band=OLTARIS_BAND),
        Row("kernel.Q50", "kernel", "Q-bar @50 (organ-effective) vs OLTARIS", raw["Q50"],
            ref=OLTARIS_QBAR, band=OLTARIS_BAND),
    ] + [Row(f"kernel.{k}", "kernel", f"Q-bar @50 {lab}", raw[k])
         for k, lab in (("Q50skin", "skin shell"), ("Q50sphere", "sphere volume mean"))
         if raw.get(k) is not None]


def rows_xcheck(kernel: Optional[dict], flood: Optional[dict]) -> list:
    """Kernel vs flood Q-bar on LIKE targets (kernel @50 = its top anchor; the flood
    is the 54 g/cm2 phi400 step). Ratio kernel/flood, z on the flood's eq_rel_err
    (conservative for Q-bar = H/D, correlated errors). Absent inputs -> no row."""
    if not kernel or not flood:
        return []
    st = flood.get("git", "")
    out = []
    pairs = (("xcheck.q_sphere", "Q-bar kernel sphere vs flood phantom", "Q50sphere",
              "qbar_phantom", "phantom_eq_rel_err"),
             ("xcheck.q_skin", "Q-bar kernel skin shell vs flood skin lining", "Q50skin",
              "qbar", "eq_rel_err"))
    for key, lab, kk, fk, ek in pairs:
        kq, fq = kernel.get(kk), flood.get(fk)
        if kq is None or fq is None:
            continue
        rel = flood.get(ek)
        out.append(Row(key, "xcheck", lab, kq, ref=fq,
                       ref_sigma=None if rel is None else fq * rel,
                       band=None if rel is not None else XCHECK_BAND, stamp=st,
                       note="kernel @50 (top anchor) vs flood 54 g/cm2 R300, phi400"))
    return out


def rows_spe(raw: dict) -> list:
    rel = raw.get("bfo_rel")
    rows = []
    if "bfo_mgy_eq" in raw:   # pre-2026-12-08 runs stored the 6-11 cm NASA-H "bfo_msv"
        rows.append(Row("spe.feb_bfo", "spe", "Feb-1956 BFO (RBE 1.5 x D, 3-6 cm), "
                        "200 mm Al dome", raw["bfo_mgy_eq"], sigma=None, unit="mGy-Eq",
                        note=f"fold; MC+spectrum +-{100 * rel:.0f}%" if rel else "fold"))
    if raw.get("effective_msv") is not None:
        rows.append(Row("spe.feb_eff", "spe", "Feb-1956 effective (NASA Q), 200 mm Al "
                        "dome", raw["effective_msv"], unit="mSv"))
    return rows + [
            Row("spe.feb_skin", "spe", "Feb-1956 skin, 200 mm Al dome", raw["skin_msv"],
                unit="mSv")]


def rows_phi_field(raw: dict) -> list:
    return [Row("phi_field.flux_swing", "phi_field", "free-field p flux 400/1100",
                raw["flux400"] / raw["flux1100"], unit="x",
                note="source wiring; expected ABOVE the shielded band")]


def _mc_sigma(r: dict, value_key: str, rel_key: str = "eq_rel_err",
              fallback: str = "rel_err") -> Optional[float]:
    rel = r.get(rel_key) or r.get(fallback)
    return None if rel is None or r.get(value_key) is None else r[value_key] * rel


def rows_phi54(raws: dict) -> list:
    """raws: {phi: raw step dict} (any subset)."""
    out = []
    r4 = raws.get(400.0)
    if r4:
        st = r4.get("git", "")
        out.append(Row("phi54.D400", "oltaris54", "D (skin) phi400 vs OLTARIS TOTAL",
                       r4["D_mgy_day"], sigma=_mc_sigma(r4, "D_mgy_day", "rel_err"),
                       unit="mGy/d", ref=OLTARIS_D_MGY_DAY, band=OLTARIS_BAND, stamp=st))
        # Q-bar = H/D from the same histories: errors are correlated, so the
        # dose-equivalent rel_err is a conservative (upper) bound on Q-bar's.
        out.append(Row("phi54.Q400", "oltaris54", "Q-bar phi400 vs OLTARIS",
                       r4["qbar"], sigma=_mc_sigma(r4, "qbar"), ref=OLTARIS_QBAR,
                       band=OLTARIS_BAND, stamp=st))
    for phi in (400.0, 650.0, 1100.0):
        r = raws.get(phi)
        if r:
            out.append(Row(f"phi54.E{phi:g}", "phi54", f"E (skin) phi{phi:g}",
                           r["E_msv_yr"], sigma=_mc_sigma(r, "E_msv_yr"),
                           unit="mSv/yr", stamp=r.get("git", "")))
    r11 = raws.get(1100.0)
    if r4 and r11:
        sw = r4["E_msv_yr"] / r11["E_msv_yr"]
        rel = math.hypot(r4.get("eq_rel_err") or r4.get("rel_err") or 0.0,
                         r11.get("eq_rel_err") or r11.get("rel_err") or 0.0)
        out.append(Row("phi54.swing", "phi54", "solar-min:max swing E400/E1100", sw,
                       sigma=sw * rel, unit="x", ref=SWING_BAND[1], band=(
                           SWING_BAND[0] / SWING_BAND[1], 1.0), soft=True,
                       note="free-space 1.9-2.26x is an UPPER bound for the 2pi sky"))
    return out


def rows_lnd(raw: dict) -> list:
    st = raw.get("git", "")
    ch = raw.get("si_charged_ugy_h")
    rel = raw.get("si_charged_rel_err") or raw.get("rel_err")
    out = [Row("lnd.si_charged", "lnd", "Si charged dose vs LND (bare3m, 300 um)", ch,
               sigma=None if ch is None or rel is None else ch * rel, unit="uGy/h Si",
               ref=LND_CHARGED_SI[0], ref_sigma=LND_CHARGED_SI[1], stamp=st)]
    h, d = raw.get("si_doseeq_charged_usv_h"), ch
    q = h / d if (h is not None and d) else None
    q_rel = raw.get("si_doseeq_charged_rel_err") or rel      # conservative, as Q-bar
    out.append(Row("lnd.q_charged", "lnd", "Si charged <Q> vs LND", q,
                   sigma=None if q is None or q_rel is None else q * q_rel,
                   ref=LND_QBAR_CHARGED[0], ref_sigma=LND_QBAR_CHARGED[1], stamp=st))
    out.append(Row("lnd.si_neutral", "lnd", "Si neutral (reported, NOT gated)",
                   raw.get("si_neutral_ugy_h"), unit="uGy/h Si", stamp=st,
                   note="LND 3.1 is platform/lander-dominated"))
    return out


def rows_buried(raws: dict, baseline: Optional[dict] = None) -> list:
    """raws: {overhead g/cm2: run_one row}. Self-regression per depth plus the
    attenuation length between the shallowest and deepest depth run."""
    base = BURIED_BASELINE if baseline is None else baseline
    out = []
    for g in sorted(raws):
        r = raws[g]
        rel = float(r.get("skin_eq_rel") or r.get("skin_rel") or 0.0) or None
        out.append(Row(f"buried.skin{g:g}", "buried", f"skin E, {g:g} g/cm2 overhead",
                       float(r["skin_msv"]), sigma=None if rel is None
                       else float(r["skin_msv"]) * rel, unit="mSv/yr",
                       stamp=r.get("git", "")))
    if len(raws) >= 2:
        g1, g2 = min(raws), max(raws)
        e1, e2 = float(raws[g1]["skin_msv"]), float(raws[g2]["skin_msv"])
        r1 = float(raws[g1].get("skin_eq_rel") or raws[g1].get("skin_rel") or 0.0)
        r2 = float(raws[g2].get("skin_eq_rel") or raws[g2].get("skin_rel") or 0.0)
        lam, slam = _atten(g1, e1, r1, g2, e2, r2)
        out.append(Row(f"buried.lambda{g1:g}_{g2:g}", "buried",
                       f"skin attenuation length {g1:g}->{g2:g}", lam, sigma=slam,
                       unit="g/cm2"))
    return out


def _atten(x1, e1, r1, x2, e2, r2):
    lr = math.log(e1 / e2)
    if lr <= 0:
        return None, None
    lam = (x2 - x1) / lr
    return lam, lam * math.hypot(r1, r2) / lr


def buried_baselines(depths) -> dict:
    """Baseline entries for the buried rows (per depth + lambda between ends)."""
    b = {}
    for g in depths:
        if g in BURIED_BASELINE:
            v, r, lab = _buried_ref(g)
            b[f"buried.skin{g:g}"] = (v, r, "2026-12-11" if g in BURIED_SEEDS
                                      else "2026-11-26", lab)
    ds = sorted(depths)
    if len(ds) >= 2 and ds[0] in BURIED_BASELINE and ds[-1] in BURIED_BASELINE:
        (v1, r1, _), (v2, r2, _) = _buried_ref(ds[0]), _buried_ref(ds[-1])
        lam, _ = _atten(ds[0], v1, 0, ds[-1], v2, 0)
        rel = math.hypot(r1, r2) / math.log(v1 / v2)
        b[f"buried.lambda{ds[0]:g}_{ds[-1]:g}"] = (lam, rel, "2026-12-11", "derived")
    return b


def rows_crater(raw: dict) -> list:
    pts = {round(p["wall_gcm2"], 3): p for p in raw["points"]}
    out = []
    for depth, q_ref, s_ref, label in CRATER_REFS:
        p = pts.get(round(depth, 3))
        q = None if p is None else p.get("qbar_waterpoint_native")
        key = "crater.q0" if depth == 0 else f"crater.q{depth:g}"
        out.append(Row(key, "crater", f"water-point <Q> @{depth:g} g/cm2 Al vs {label}",
                       q, ref=q_ref, ref_sigma=s_ref,
                       band=None if s_ref is not None else CRATER_BAND,
                       note=raw.get("source", "")))
    return out


# ---------------------------------------------------------------------------
# Stamp
# ---------------------------------------------------------------------------
def stamp(extra: Optional[dict] = None) -> dict:
    from lunarsim import dosimetry
    kern = {p.name: dosimetry._file_digest(p) for p in sorted(DATA_DIR.glob("*.json"))
            if "candidate" not in p.name and "_pretail" not in p.name}
    return {"provenance": dosimetry.provenance(engine="validation_suite"),
            "kernels": kern, "cal": dosimetry.OUTER_GAUGE_ANCHOR_CAL,
            "env": {k: v for k, v in os.environ.items() if k.startswith("LUNARSIM_")},
            "argv": sys.argv[1:], **(extra or {})}


def _git() -> str:
    from lunarsim import dosimetry
    return dosimetry._git_state()


# ---------------------------------------------------------------------------
# Steps (side-effecting; each returns a JSON-able raw dict)
# ---------------------------------------------------------------------------
AL_DENSITY = 2.7


def _al_dome(name, ad_gcm2, r_cm):
    from lunarsim.spec import HabitatSpec, WallLayer
    return HabitatSpec(name=name, shape="dome", inner_radius_cm=r_cm,
                       walls=[WallLayer(material="aluminium",
                                        thickness_cm=ad_gcm2 / AL_DENSITY)])


def step_kernel(args) -> dict:
    from lunarsim import dosimetry as D
    out = {"git": _git()}
    for ad, tag in ((19.0, "19"), (50.0, "50")):
        a = D.assess_gcr_thinwall(_al_dome(f"val_al{tag}", ad, 400.0), phi_MV=400.0)
        out[f"E{tag}"] = None if a is None else a.annual_msv
        out[f"D{tag}"] = None if a is None else a.dose_rate_ugy_day / 1e3
        out[f"Q{tag}"] = None if a is None else a.quality_factor
    from paper import qbar_breakdown as QB
    kb = QB.kernel_breakdown(50.0, 400.0)
    out["Q50skin"] = QB.qbar(kb["bands"]["skin"])
    out["Q50sphere"] = QB.qbar(kb["bands"]["sphere"])
    return out


def phi54_spec():
    from lunarsim.spec import HabitatSpec, WallLayer
    return HabitatSpec(name="phi_sweep_ref", shape="dome", inner_radius_cm=300.0,
                       walls=[WallLayer(material="aluminium", thickness_cm=20.0)],
                       regolith_site="mare")


def spe_dome_spec():
    from lunarsim.spec import HabitatSpec, WallLayer
    return HabitatSpec(name="val_spe_200mm", shape="dome", inner_radius_cm=250.0,
                       walls=[WallLayer(material="aluminium", thickness_cm=20.0)],
                       regolith_site="mare")


def step_spe(args) -> dict:
    from lunarsim import dosimetry as D
    from lunarsim.bridge import WORST_CASE_SPE

    class _R:
        pass
    r = _R()
    r.spec = spe_dome_spec()
    a = D.assess_spe(r, WORST_CASE_SPE, skin=False)
    return {"git": _git(), "bfo_mgy_eq": a.bfo_mgy_eq, "skin_msv": a.skin_msv,
            "effective_msv": a.effective_msv,
            "bfo_rel": a.bfo_total_rel_err, "kernel_material": a.kernel_material,
            "spectrum": a.spectrum}


def step_phi_field(args) -> dict:
    from lunarsim import dosimetry as D
    return {"git": _git(), "flux400": D.gcr_scalar_fluence_rate(400.0),
            "flux1100": D.gcr_scalar_fluence_rate(1100.0)}


def _bias(spec, args):
    if args.source == "plain":
        return None
    from lunarsim import jobs
    return jobs.default_source_bias(spec)


def _progress(tag):
    def cb(done, total, rel):
        r = f"{rel:.3f}" if rel is not None else "-"
        print(f"    [{tag}] batch {done}/{total}  rel {r}", flush=True)
    return cb


def step_phi54(args, phi: float) -> dict:
    from dataclasses import replace as _dc_replace
    from lunarsim import dosimetry as D, jobs
    from lunarsim.bridge import FULL_RUN
    spec = phi54_spec()
    sb = _bias(spec, args)
    t0 = time.time()
    cc = jobs.run_composition(spec, tier=_dc_replace(FULL_RUN, phi_mv=phi),
                              target_rel_err=args.rel_err, min_batches=args.min_batches,
                              max_batches=args.max_batches, converge_on="both",
                              phantom_slack=2.0, source_bias=sb,
                              seed_offset=args.seed_offset, progress_cb=_progress(f"phi{phi:g}"))
    if not cc.ok:
        raise RuntimeError(f"phi54 {phi:g}: run failed rc={cc.returncode}\n{cc.log_tail[-2000:]}")
    a = D.assess_composition(cc.species_results, phi_MV=phi, skin=True)
    ap = D.assess_composition(cc.species_results, phi_MV=phi, skin=False)
    return {"git": _git(), "phi": phi, "E_msv_yr": a.annual_msv,
            "D_mgy_day": a.dose_rate_ugy_day / 1e3, "qbar": a.quality_factor,
            "rel_err": a.rel_err, "eq_rel_err": a.eq_rel_err,
            "qbar_phantom": None if ap is None else ap.quality_factor,
            "phantom_eq_rel_err": None if ap is None else ap.eq_rel_err,
            "source_bias": None if sb is None else [sb.fraction, sb.margin_cm],
            "batches": min(r.n_batches for _, r in cc.species_results),
            "wall_s": round(time.time() - t0, 1),
            "provenance": D.provenance_str(a.provenance)}


def step_lnd(args) -> dict:
    from paper import lnd_absolute_recheck as L
    from lunarsim import geometry as G
    prev = os.environ.get(G.SI_DETECTOR_ENV)
    os.environ[G.SI_DETECTOR_ENV] = f"{L.SI_DETECTOR_DEFAULT_UM:g}"
    try:
        ns = argparse.Namespace(rel_err=args.rel_err, min_batches=2,
                                max_batches=max(args.max_batches, 10),
                                seed_offset=args.seed_offset,
                                source_bias=_bias(L.POINTS["bare3m"](), args))
        row = L.run_point("bare3m", ns)
    finally:                       # the detector must not leak into later steps
        if prev is None:
            os.environ.pop(G.SI_DETECTOR_ENV, None)
        else:
            os.environ[G.SI_DETECTOR_ENV] = prev
    if not row.get("ok"):
        raise RuntimeError("lnd bare3m run failed")
    row["git"] = _git()
    return row


def step_buried(args, g: float) -> dict:
    from paper import buried_depth_series as B
    from lunarsim.bridge import FULL_RUN
    row = B.wsf.run_one(B.buried_spec(g), FULL_RUN, "beam", args.buried_rounds, 0.0,
                        args.seed_offset)
    row.update(B.describe(g))
    row["git"] = _git()
    return row


def step_crater(args) -> dict:
    d = Path(args.crater_dir)
    from lunarsim.kernel_gen import let_harness as LH
    from lunarsim import dosimetry
    dosimetry.set_lis_form(dosimetry.KERNEL_LIS_FORM)
    man = json.loads((d / "manifest.json").read_text())
    comp = man.get("composition", LH.LET_COMPOSITION)
    mat = "aluminium" if "aluminium" in man["materials"] else man["materials"][0]
    res = LH._collect_material(d / "runs", mat, man["grid_gcm2"], man["seeds"], comp,
                               LH.PHI_DEFAULT_MV, dosimetry)
    return {"git": _git(), "source": str(d), "material": mat, "points": res["points"]}


@dataclass
class Step:
    name: str
    group: str
    fast: bool
    cost: str
    run: Callable


def steps(args) -> list:
    s = [Step("kernel", "kernel", True, "seconds", step_kernel),
         Step("spe", "spe", True, "seconds", step_spe),
         Step("phi_field", "phi_field", True, "seconds", step_phi_field)]
    if getattr(args, "crater_dir", None):
        s.append(Step("crater", "crater", True, "seconds (re-fold, no MC)", step_crater))
    for phi in (400.0, 650.0, 1100.0):
        s.append(Step(f"phi54_{phi:g}", "phi54", False, "MC, full tier",
                      lambda a, p=phi: step_phi54(a, p)))
    s.append(Step("lnd_bare3m", "lnd", False, "MC, full tier", step_lnd))
    for g in args.buried_depths:
        s.append(Step(f"buried_{g:g}", "buried", False, "MC, ~3.3 h (2026-11-26)",
                      lambda a, gg=g: step_buried(a, gg)))
    only = set(args.only or [])
    return [x for x in s if (not only or x.group in only) and (x.fast or not args.fast)]


# ---------------------------------------------------------------------------
# Collect rows from a suite directory
# ---------------------------------------------------------------------------
def _load(d: Path, name: str) -> Optional[dict]:
    p = d / f"{name}.json"
    return json.loads(p.read_text())["raw"] if p.exists() else None


def collect_rows(d: Path) -> list:
    rows = []
    for name, fn in (("kernel", rows_kernel), ("spe", rows_spe),
                     ("phi_field", rows_phi_field), ("crater", rows_crater)):
        raw = _load(d, name)
        if raw is not None:
            for r in fn(raw):
                r.stamp = r.stamp or raw.get("git", "")
                rows.append(r)
    phis = {float(p.stem.split("_", 1)[1]): json.loads(p.read_text())["raw"]
            for p in d.glob("phi54_*.json")}
    rows += rows_phi54(phis)
    rows += rows_xcheck(_load(d, "kernel"), phis.get(400.0))
    lnd = _load(d, "lnd_bare3m")
    if lnd is not None:
        rows += rows_lnd(lnd)
    bur = {float(p.stem.split("_", 1)[1]): json.loads(p.read_text())["raw"]
           for p in d.glob("buried_*.json")}
    rows += rows_buried(bur)
    return rows


def baselines_from(d: Path) -> dict:
    """A previous suite run as the baseline set: {key: (value, rel, tag, '')}."""
    out = {}
    for r in collect_rows(d):
        if r.value is not None:
            rel = (r.sigma / r.value) if (r.sigma and r.value) else None
            out[r.key] = (r.value, rel, d.name, "")
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
COLS = ("bench", "quantity", "tool", "ref", "compare", "verdict", "baseline", "drift")


def _fmt(v, s=None, unit=""):
    if v is None:
        return "-"
    t = f"{v:.4g}"
    if s:
        t += f" +-{100 * s / v:.1f}%" if v else ""
    return f"{t} {unit}".strip()


def table(rows: list) -> list:
    out = []
    for r in rows:
        ref = "-" if r.ref is None else (
            f"{r.ref:g}" + (f" +-{r.ref_sigma:g}" if r.ref_sigma is not None else ""))
        out.append({"bench": r.bench, "quantity": r.quantity,
                    "tool": _fmt(r.value, r.sigma, r.unit), "ref": ref,
                    "compare": r.compare, "verdict": r.verdict,
                    "baseline": r.baseline, "drift": r.drift, "git": r.stamp,
                    "note": r.note})
    return out


def report(d: Path, against: Optional[Path] = None, quiet: bool = False) -> list:
    d = Path(d)
    rows = collect_rows(d)
    base = dict(BASELINES)
    bur = sorted(float(p.stem.split("_", 1)[1]) for p in d.glob("buried_*.json"))
    base.update(buried_baselines(bur))
    if against is not None:
        base = baselines_from(Path(against))
    rows = [finish(r, base) for r in rows]
    tab = table(rows)
    hdr = d / "stamp.json"
    st = json.loads(hdr.read_text()) if hdr.exists() else {}
    gits = sorted({t["git"] for t in tab if t["git"]})
    lines = [f"VALIDATION SUITE  {d}",
             f"stamp: {_prov_line(st)}",
             f"baselines: {'suite run ' + str(against) if against else 'memory (dated per row)'}"]
    if len(gits) > 1:
        lines.append(f"WARNING: steps ran on different code: {', '.join(gits)}")
    w = {c: max(len(c), *(len(t[c]) for t in tab)) if tab else len(c) for c in COLS}
    lines.append("  ".join(c.upper().ljust(w[c]) for c in COLS))
    lines.append("  ".join("-" * w[c] for c in COLS))
    for t in tab:
        lines.append("  ".join(t[c].ljust(w[c]) for c in COLS))
    notes = [f"  {t['bench']}/{t['quantity']}: {t['note']}" for t in tab if t["note"]]
    known = [f"  {k}: {v}" for k, v in KNOWN.items() if any(r.key == k for r in rows)]
    if notes:
        lines += ["", "notes:"] + notes
    if known:
        lines += ["", "KNOWN (documented, explained offsets; watch DRIFT):"] + known
    counts = {}
    for t in tab:
        counts[t["verdict"]] = counts.get(t["verdict"], 0) + 1
    drifts = [t for t in tab if t["drift"].startswith(("DRIFT", "CHANGED"))]
    lines += ["", "summary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
              + f"; drift/changed {len(drifts)}"]
    text = "\n".join(lines)
    (d / "report.txt").write_text(text + "\n")
    with (d / "table.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(COLS) + ["git", "note"])
        wr.writeheader()
        wr.writerows(tab)
    if not quiet:
        print(text)
    return rows


def _prov_line(st: dict) -> str:
    p = st.get("provenance") or {}
    keys = ("git", "model", "lis_form", "cal", "rings", "date")
    s = " ".join(f"{k}={p[k]}" for k in keys if k in p)
    if st.get("source"):
        s += f" source={st['source']} seed_offset={st.get('seed_offset')}"
    if st.get("kernels"):
        s += f" kernels={len(st['kernels'])}"
    return s or "(none)"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_run_args(ap):
    ap.add_argument("--only", nargs="*", choices=("kernel", "spe", "phi_field", "crater",
                                                  "phi54", "lnd", "buried"))
    ap.add_argument("--fast", action="store_true", help="deterministic folds only")
    ap.add_argument("--source", choices=("production", "plain"), default="production",
                    help="production = GUI default (f0.2 bias <=100 g/cm2); plain = beam")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--rel-err", type=float, default=0.05)
    ap.add_argument("--min-batches", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=12)
    ap.add_argument("--buried-depths", nargs="*", type=float, default=list(BURIED_DEFAULT))
    ap.add_argument("--buried-rounds", type=int, default=12)
    ap.add_argument("--crater-dir", default=None,
                    help="existing let_harness output dir (manifest.json + runs/)")


def cmd_plan(args) -> int:
    print(f"source {args.source}, seed offset {args.seed_offset}, rel_err {args.rel_err}, "
          f"batches {args.min_batches}-{args.max_batches}")
    for s in steps(args):
        print(f"  {s.name:14s} {'fast' if s.fast else 'MC  '}  {s.cost}")
    if not args.crater_dir:
        print("  crater         skipped (pass --crater-dir runs/let_perelem to re-fold)")
    return 0


def cmd_run(args) -> int:
    d = Path(args.out) if args.out else OUT_ROOT / time.strftime("%Y%m%dT%H%MZ", time.gmtime())
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "stamp.json").exists() or args.force:
        (d / "stamp.json").write_text(json.dumps(
            stamp({"source": args.source, "seed_offset": args.seed_offset}), indent=2))
    print(f"suite dir {d}", flush=True)
    for s in steps(args):
        p = d / f"{s.name}.json"
        if p.exists() and not args.force:
            print(f"  {s.name}: done, skipped", flush=True)
            continue
        print(f"== {s.name}", flush=True)
        t0 = time.time()
        raw = s.run(args)
        p.write_text(json.dumps({"raw": raw, "utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_s": round(time.time() - t0, 1)},
            indent=2, default=str))
        report(d, quiet=True)          # table stays current after every step
    print()
    report(d)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    _add_run_args(p)
    r = sub.add_parser("run")
    _add_run_args(r)
    r.add_argument("--out", default=None)
    r.add_argument("--force", action="store_true")
    q = sub.add_parser("report")
    q.add_argument("dir")
    q.add_argument("--against", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "run":
        return cmd_run(args)
    report(Path(args.dir), Path(args.against) if args.against else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
