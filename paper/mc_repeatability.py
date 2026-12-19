#!/usr/bin/env python3
"""MC repeatability (seed scatter) + physics-list A/B on the production flood.

Two questions from the 2026-12-17 midterm feedback, one harness:

1. SEED VARIABILITY. Do independent seeds of the SAME design scatter by about the
   error bar the tool reports? Each flood run reports a batch-SEM rel_err (absorbed)
   and eq_rel_err (dose equivalent / E). The test: N seeds of one design, then
     * chi2/dof of the N values about their weighted mean, using the REPORTED errors
       (~1 if the errors are honest, >1 if they are too small),
     * sd ratio = sample SD of the N values / rms reported error (same idea, no
       weighting; its own 1-sigma uncertainty is ~1/sqrt(2(N-1))).
   This is a statement about the error bars, not about the dose.

2. PHYSICS LIST. Production transports with FTFP_BERT_HP (bridge.PHYSICS, REDMoon
   choice). The alternatives here are two other Geant4 reference lists that TOPAS
   accepts by name in Ph/Default/Type:
     qgsp      QGSP_BIC_HP  (binary cascade for nucleons/light ions below ~10 GeV)
     shielding Shielding    (Geant4's list aimed at shielding / deep penetration)
   All three carry the high-precision (HP) neutron transport. Each config runs on the
   SAME seed offsets as the production seeds, so the production seed set doubles as
   its baseline. Read-out: config / FTFP ratio for phantom E, skin E and absorbed,
   with raw errors AND errors inflated by sqrt(chi2/dof) of the FTFP seed scatter
   when that exceeds 1 (honest when the seed study shows under-stated bars).
   Earlier thin-wall test (paper/fragmentation_sensitivity.py, QMD ion model):
   +7.4% Q-bar, ~3% run-to-run noise.

How the list is swapped: bridge.build_parameter_file writes
s:Ph/Default/Type = "{bridge.PHYSICS}" (absolute, overrides include chains) and reads
the module global at call time; this harness sets it for one run and restores it in a
finally block. Production code is not changed; the CSV records the list per row (the
dosimetry provenance stamp does not carry it).

Runs: the dome designs of paper/orbit_flood_check.py (al19, al30, al54; surface,
production tier), plain Beam source, continuous sampling, full composition,
converge_on both, FIXED rounds via weighted_source_fom.run_one. Seed offsets
SEED_BASE + 1000*k (k = 0..N-1); SEED_BASE 10000 keeps clear of the 0-3000 offsets
used elsewhere. Rows already in the CSV (same design, physics, offset, rounds, tier)
are skipped, so an interrupted run resumes where it stopped.

TARGET-BLIND: no external dose enters. CAL, kernels and flood code untouched; the
production list stays FTFP_BERT_HP whatever this shows -- a change is the user's call.

Usage
-----
  python3 paper/mc_repeatability.py run --dry-run
  # PC, in tmux. Smoke-test that TOPAS accepts the alternative list names first:
  .venv/bin/python paper/mc_repeatability.py run --physics qgsp shielding --seeds 1 --rounds 1 --tier quick --csv runs/mc_rep_smoke.csv
  # seed study (production list, 6 seeds):
  .venv/bin/python paper/mc_repeatability.py run --physics ftfp --seeds 6 | tee runs/mc_rep_seeds.log
  # physics A/B on the first 3 of those seeds:
  .venv/bin/python paper/mc_repeatability.py run --physics qgsp shielding --seeds 3 | tee runs/mc_rep_phys.log
  .venv/bin/python paper/mc_repeatability.py report
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for p in (_REPO, _REPO / "paper"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import orbit_flood_check as ofc            # noqa: E402  (designs, append-row pattern)
import weighted_source_fom as wsf          # noqa: E402

CSV_DEFAULT = _REPO / "paper" / "mc_repeatability.csv"
PHYSICS_LISTS = {"ftfp": "FTFP_BERT_HP", "qgsp": "QGSP_BIC_HP", "shielding": "Shielding"}
REFERENCE = "ftfp"
SEED_BASE = 10000
SEED_STEP = 1000
DESIGNS = ("al19", "al30", "al54")
# (label, value column, relative-error column)
QUANTITIES = (("phantom E", "phantom_msv", "e_ph"),
              ("skin E", "skin_msv", "e_sk"),
              ("phantom D", "phantom_mgy_d", "phantom_rel"),
              ("skin D", "skin_mgy_d", "skin_rel"))
FIELDS = ["design", "physics", "physics_list", "areal_gcm2", "tier", "rounds", "wall_s",
          "total_primaries", "phantom_msv", "phantom_rel", "phantom_eq_rel",
          "skin_msv", "skin_rel", "skin_eq_rel", "phantom_mgy_d", "skin_mgy_d",
          "fluence_out", "fluence_in", "seed_offset", "provenance", "utc",
          "phantom_species"]


def seed_offsets(n: int, start: int = 0) -> list[int]:
    return [SEED_BASE + SEED_STEP * k for k in range(start, start + n)]


@contextlib.contextmanager
def physics_list(name: str):
    """Set bridge.PHYSICS to a Geant4 reference list for the duration, then restore."""
    from lunarsim import bridge
    old = bridge.PHYSICS
    bridge.PHYSICS = name
    try:
        yield
    finally:
        bridge.PHYSICS = old


# ---------------------------------------------------------------- statistics
def chi2_sf(x: float, k: int) -> float:
    """Upper tail P(chi2_k >= x) via the regularised upper incomplete gamma Q(k/2, x/2)."""
    if k <= 0:
        return float("nan")
    if x <= 0:
        return 1.0
    a, z = k / 2.0, x / 2.0
    lg = math.lgamma(a)
    if z < a + 1.0:                                   # series for P, return 1 - P
        term = s = 1.0 / a
        n = a
        for _ in range(500):
            n += 1.0
            term *= z / n
            s += term
            if abs(term) < abs(s) * 1e-14:
                break
        return max(0.0, 1.0 - s * math.exp(-z + a * math.log(z) - lg))
    b = z + 1.0 - a                                   # Lentz continued fraction for Q
    c, d = 1.0 / 1e-300, 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return min(1.0, math.exp(-z + a * math.log(z) - lg) * h)


def scatter(values: list[float], rels: list[float]) -> dict:
    """Seed-scatter statistics of independent samples with REPORTED relative errors."""
    n = len(values)
    if not all(math.isfinite(r) and r > 0 for r in rels):
        # no usable batch error (e.g. a 1-batch smoke run): plain mean, scatter only
        mu = sum(values) / n
        sd = (math.sqrt(sum((v - mu) ** 2 for v in values) / (n - 1)) / mu
              if n > 1 else float("nan"))
        nan = float("nan")
        return {"n": n, "mean": mu, "rel_pooled": nan, "rms_rel_reported": nan,
                "chi2": nan, "dof": max(n - 1, 0), "chi2_dof": nan, "p": nan,
                "sd_rel": sd, "sd_ratio": nan, "sd_ratio_err": nan, "birge": 1.0}
    sig = [v * r for v, r in zip(values, rels)]
    w = [1.0 / s ** 2 for s in sig]
    m = sum(wi * v for wi, v in zip(w, values)) / sum(w)
    out = {"n": n, "mean": m, "rel_pooled": (1.0 / sum(w)) ** 0.5 / m,
           "rms_rel_reported": math.sqrt(sum(r * r for r in rels) / n)}
    if n < 2:
        out.update(chi2=float("nan"), dof=0, chi2_dof=float("nan"), p=float("nan"),
                   sd_rel=float("nan"), sd_ratio=float("nan"), sd_ratio_err=float("nan"),
                   birge=1.0)
        return out
    chi2 = sum(((v - m) / s) ** 2 for v, s in zip(values, sig))
    mu = sum(values) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in values) / (n - 1))
    rms_sig = math.sqrt(sum(s * s for s in sig) / n)
    out.update(chi2=chi2, dof=n - 1, chi2_dof=chi2 / (n - 1), p=chi2_sf(chi2, n - 1),
               sd_rel=sd / mu, sd_ratio=sd / rms_sig,
               sd_ratio_err=(sd / rms_sig) / math.sqrt(2.0 * (n - 1)),
               birge=max(1.0, math.sqrt(chi2 / (n - 1))))
    return out


def ratio(a: float, ea: float, b: float, eb: float) -> tuple[float, float]:
    """a/b and its absolute 1-sigma error from relative errors ea, eb."""
    r = a / b
    return r, r * math.hypot(ea, eb)


def _mean_sem(xs: list[float]) -> tuple[float, float]:
    """Unweighted mean and its standard error (NaN SEM for n < 2)."""
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, float("nan")
    return mu, math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1) / n)


def robust_ratios(alt: list[float], ref: list[float]) -> dict:
    """Weight-free alt/ref ratios over paired seeds.

    The error-weighted ratio above is biased when the error is a fixed FRACTION of
    the value (phantom E): a low draw gets a small absolute error and dominates the
    weighted mean. (2026-12-19: QGSP phantom E read 0.72 weighted vs 0.86 plain.)
    plain  = mean(alt) / mean(ref), error from the two SEMs.
    paired = mean over seeds of alt_i / ref_i, error = SEM of those ratios.
    """
    ma, ea = _mean_sem(alt)
    mr, er = _mean_sem(ref)
    q = ma / mr
    eq = q * math.hypot(ea / ma, er / mr)
    pq, epq = _mean_sem([a / b for a, b in zip(alt, ref)])
    return {"plain": q, "plain_err": eq, "paired": pq, "paired_err": epq}


# ---------------------------------------------------------------- CSV
def load(path: Path) -> dict:
    """(design, physics) -> list of normalised rows (last row per seed offset/rounds/tier)."""
    last = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            last[(r["design"], r["physics"], r["seed_offset"], r["rounds"], r["tier"])] = r
    out: dict = {}
    for (d, ph, so, _rd, _t), r in sorted(last.items(), key=lambda kv: (kv[0][0], kv[0][1],
                                                                       int(kv[0][2]))):
        n = _norm_row(r)
        n["seed_offset"] = int(so)
        out.setdefault((d, ph), []).append(n)
    return out


def _norm_row(r: dict) -> dict:
    """wsf._norm, but a blank cell (a 1-batch run has no batch error) reads as NaN
    instead of crashing; scatter() then shows that quantity's error as n/a."""
    return wsf._norm({k: (v if v not in ("", None) else "nan") for k, v in r.items()})


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {(r["design"], r["physics"], int(r["seed_offset"]), int(r["rounds"]),
                 r["tier"]) for r in csv.DictReader(f)}


# ---------------------------------------------------------------- run
def plan(args) -> list[tuple[str, str, int]]:
    """(design, physics, seed_offset) still to run, seed-major so a partial run leaves
    every physics config with the same seeds."""
    tier = ofc.arm_tier(args.tier, "surface", 0.0)
    done = done_keys(args.csv)
    out = []
    for so in seed_offsets(args.seeds, args.seed_start):
        for d in args.designs:
            for ph in args.physics:
                if (d, ph, so, args.rounds, tier.name) not in done:
                    out.append((d, ph, so))
    return out


def cmd_run(args) -> None:
    specs = ofc.designs()
    tier = ofc.arm_tier(args.tier, "surface", 0.0)
    todo = plan(args)
    print(f"tier {tier.name} ({tier.rings}x{tier.azimuth}x{tier.histories}), rounds "
          f"{args.rounds}, designs {' '.join(args.designs)}, physics "
          f"{' '.join(f'{p}={PHYSICS_LISTS[p]}' for p in args.physics)}, seed offsets "
          f"{seed_offsets(args.seeds, args.seed_start)}, csv {args.csv}")
    print(f"{len(todo)} runs to do (rows already in the CSV are skipped)")
    for d, ph, so in todo:
        print(f"  {d:5s} {ph:9s} seed {so}")
    if args.dry_run:
        from lunarsim import bridge
        with physics_list(PHYSICS_LISTS[args.physics[0]]):
            txt = bridge.build_parameter_file(specs[args.designs[0]], tier, "src.txt", "env.txt")
        line = [l for l in txt.splitlines() if l.startswith("s:Ph/Default/Type")]
        print(f"param check ({args.physics[0]}): {line}")
        return
    for d, ph, so in todo:
        print(f"== {d} {ph} ({PHYSICS_LISTS[ph]}) seed {so}", flush=True)
        with physics_list(PHYSICS_LISTS[ph]):
            row = wsf.run_one(specs[d], tier, "beam", args.rounds, 0.0, so)
        row.update(design=d, physics=ph, physics_list=PHYSICS_LISTS[ph])
        append_row(args.csv, row)
        print(f"   phantom {row['phantom_msv']:.1f} mSv/yr  skin {row['skin_msv']:.1f}  "
              f"wall {row['wall_s']:.0f} s", flush=True)
    report(args.csv)


def append_row(path: Path, row: dict) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------- report
def report(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"no results yet: {path}")
    groups = load(path)
    res = {}
    print("\n1. SEED SCATTER vs reported error (per design / physics list)")
    print("   chi2/dof ~1 and sd ratio ~1 = honest error bars; >1 = bars too small. "
          "sd ratio +- is its own 1-sigma.")
    print(f"   {'design':6} {'physics':9} {'quantity':10} {'n':>2} {'mean':>9} "
          f"{'sd %':>6} {'rep %':>6} {'sd ratio':>13} {'chi2/dof':>9} {'p':>6}")
    for (d, ph), rows in sorted(groups.items()):
        for lab, val, rel in QUANTITIES:
            s = scatter([r[val] for r in rows], [r[rel] for r in rows])
            res[(d, ph, lab)] = s
            sd = "-" if s["n"] < 2 else f"{100 * s['sd_rel']:6.2f}"
            sr = "-" if s["n"] < 2 else f"{s['sd_ratio']:5.2f}+-{s['sd_ratio_err']:.2f}"
            cd = "-" if s["n"] < 2 else f"{s['chi2_dof']:9.2f}"
            pp = "-" if s["n"] < 2 else f"{s['p']:6.3f}"
            print(f"   {d:6} {ph:9} {lab:10} {s['n']:2d} {s['mean']:9.4g} {sd:>6} "
                  f"{100 * s['rms_rel_reported']:6.2f} {sr:>13} {cd:>9} {pp:>6}")
        e_ph = [r["eq_ok"] for r in rows]
        if not all(e_ph):
            print(f"   ({d} {ph}: {e_ph.count(False)} row(s) lack eq_rel_err -> E error "
                  "falls back to absorbed rel_err)")
    print("\n2. PHYSICS LIST vs FTFP_BERT_HP, paired on common seed offsets "
          "(raw error | error x Birge factor of the FTFP seed scatter)")
    print(f"   {'design':6} {'physics':9} {'quantity':10} {'n':>2} {'ratio':>7} "
          f"{'+-raw':>6} {'z raw':>6} {'+-infl':>7} {'z infl':>7} | "
          f"{'plain':>6} {'+-':>6} {'paired':>7} {'+-':>6}")
    for (d, ph), rows in sorted(groups.items()):
        if ph == REFERENCE or (d, REFERENCE) not in groups:
            continue
        ref_by = {r["seed_offset"]: r for r in groups[(d, REFERENCE)]}
        common = [r["seed_offset"] for r in rows if r["seed_offset"] in ref_by]
        if not common:
            print(f"   {d} {ph}: no seed offsets in common with {REFERENCE}")
            continue
        alt = [r for r in rows if r["seed_offset"] in common]
        ref = [ref_by[so] for so in common]
        for lab, val, rel in QUANTITIES:
            sa = scatter([r[val] for r in alt], [r[rel] for r in alt])
            sf = scatter([r[val] for r in ref], [r[rel] for r in ref])
            full = res.get((d, REFERENCE, lab), sf)       # Birge from ALL ftfp seeds
            b = full["birge"]
            q, eq = ratio(sa["mean"], sa["rel_pooled"], sf["mean"], sf["rel_pooled"])
            _, eqi = ratio(sa["mean"], sa["rel_pooled"] * max(b, sa["birge"]),
                           sf["mean"], sf["rel_pooled"] * b)
            res[(d, ph, lab, "ratio")] = (q, eq, eqi)
            rb = robust_ratios([r[val] for r in alt], [r[val] for r in ref])
            res[(d, ph, lab, "robust")] = rb
            fmt = lambda x, w: f"{x:{w}.3f}" if math.isfinite(x) else f"{'-':>{w}}"
            print(f"   {d:6} {ph:9} {lab:10} {len(common):2d} {q:7.3f} {eq:6.3f} "
                  f"{(q - 1) / eq:6.1f} {eqi:7.3f} {(q - 1) / eqi:7.1f} | "
                  f"{fmt(rb['plain'], 6)} {fmt(rb['plain_err'], 6)} "
                  f"{fmt(rb['paired'], 7)} {fmt(rb['paired_err'], 6)}")
    print("   plain = ratio of unweighted means; paired = mean of per-seed ratios. Prefer "
          "these for noisy (~10%+) quantities: the error-weighted ratio favours low draws "
          "when the error scales with the value.")
    print("\nCANDIDATE / diagnostic: production list stays FTFP_BERT_HP; CAL, kernels and "
          "flood untouched. Thin designs (al19) are below the flood's clean regime; "
          "read al54 first.")
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--designs", nargs="*", default=["al54"], choices=DESIGNS)
    r.add_argument("--physics", nargs="*", default=[REFERENCE], choices=list(PHYSICS_LISTS))
    r.add_argument("--seeds", type=int, default=6)
    r.add_argument("--seed-start", type=int, default=0,
                   help="first k of offset SEED_BASE + 1000k (to extend a finished set)")
    r.add_argument("--rounds", type=int, default=6)
    r.add_argument("--tier", choices=("quick", "full"), default="full")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--csv", type=Path, default=CSV_DEFAULT)
    q = sub.add_parser("report")
    q.add_argument("--csv", type=Path, default=CSV_DEFAULT)
    a = p.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a)
    else:
        report(a.csv)


if __name__ == "__main__":
    main()
