#!/usr/bin/env python3
"""Orbit (NRHO) flood check: full-MC orbit dose vs 2(1-f) x the no-floor kernel.

Why. The orbit mode (d0ac365) is a CANDIDATE. Two numbers in it are untested:
  * the FLOOD path keeps CAL 0.94932, which was anchored on the surface where the
    outer gauge also saw lunar albedo, so an orbit flood is expected to read a few
    percent low (~4% estimated, not measured);
  * the thin-wall KERNEL path folds the vacuum (pre-floor) kernel x 2(1-f), exact
    for the kernel's spherical-shell geometry but not yet compared with the flood
    in orbit, so the kernel/flood seam at ~19 g/cm2 is unmeasured there.
This harness runs the production flood with tier.orbit=True (full-sphere sky,
Moon cone f, no regolith) on the dome al19 / al54 designs of
paper/weighted_source_fom.py, plus an al30 dome built the same way (R 300 cm,
30 g/cm2 Al) so the seam has a point on its flood side below the kernel top
anchor, and prints flood vs kernel.

Arms. Each design runs twice with the SAME code and seeds: orbit (tier.orbit,
f = --moon-block) and surface (the plain production tier). Older surface flood
rows in paper/weighted_source_fom.csv span several code versions (al19 213-330
mSv/yr), so they are not used as the baseline.

Read-out, per design:
  flood/kernel, orbit and surface. At 19 g/cm2 the surface ratio is the
        production GATE_STEP (1.037 after the 2026-12-14 floor lift); the orbit
        ratio is the same seam with no ground. At 30 g/cm2 both engines are
        inside the kernel grid, so flood/kernel there says whether the orbit
        gate could move up to the 50 g/cm2 anchor. Kernel at 54 g/cm2 is beyond the
        50 g/cm2 top anchor and is marked '*' (extrapolated; diagnostic only).
  orbit/surface flood. Expected a little below 2(1-f): the surface number
        includes ground albedo the orbit has not.

Runs: plain Beam source, continuous sampling, full composition, converge_on both,
fixed rounds via weighted_source_fom.run_one. Seeds k+1+seed_offset.

TARGET-BLIND: no external dose enters run or report. CAL untouched, shipped
kernels untouched; nothing is promoted.

Usage
-----
  python3 paper/orbit_flood_check.py run --dry-run
  # PC, in tmux:
  .venv/bin/python paper/orbit_flood_check.py run | tee runs/orbit_check_s0.log
  (6 runs: al19/al30/al54 x orbit/surface, ~3 h each on 24 cores at 12 rounds)
  .venv/bin/python paper/orbit_flood_check.py report
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for p in (_REPO, _REPO / "paper"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import weighted_source_fom as wsf          # noqa: E402

CSV_DEFAULT = _REPO / "paper" / "orbit_flood_check.csv"
NRHO_F = 0.0015
DESIGNS = ("al19", "al30", "al54")
SURFACE_GATE_STEP = 1.037                  # flood/kernel E @19, 2026-12-14 floor lift
ARMS = ("orbit", "surface")
KERNEL_TOP_GCM2 = 50.0
FIELDS = ["design", "arm", "moon_block", "areal_gcm2", "tier", "rounds", "wall_s",
          "total_primaries", "phantom_msv", "phantom_rel", "phantom_eq_rel",
          "skin_msv", "skin_rel", "skin_eq_rel", "phantom_mgy_d", "skin_mgy_d",
          "fluence_out", "fluence_in", "seed_offset", "provenance", "utc",
          "phantom_species"]


def designs() -> dict:
    """weighted_source_fom's al19/al54 domes plus an al30 dome built the same way."""
    from lunarsim import HabitatSpec, WallLayer
    from lunarsim.spec import MATERIALS
    out = dict(wsf.designs())
    out["al30"] = HabitatSpec(name="wdb_al30", shape="dome", inner_radius_cm=300.0,
                              walls=[WallLayer("aluminium",
                                               30.0 / MATERIALS["aluminium"]["density"])])
    return out


def arm_tier(name: str, arm: str, moon_block: float):
    from lunarsim.bridge import QUICK_LOOK, FULL_RUN
    base = {"quick": QUICK_LOOK, "full": FULL_RUN}[name]
    if arm == "surface":
        return base
    return dataclasses.replace(base, orbit=True, moon_block=float(moon_block))


def kernel_e(spec, phi_MV: float, arm: str, moon_block: float):
    """(E mSv/yr, rel_err) of the thin-wall kernel for the arm (orbit: vacuum
    kernel x 2(1-f); surface: production floor-lifted kernel), or None."""
    from lunarsim import dosimetry
    kw = {"orbit": True, "moon_block": moon_block} if arm == "orbit" else {}
    try:
        a = dosimetry.assess_gcr_thinwall(spec, phi_MV=phi_MV, **kw)
    except (ValueError, KeyError):
        return None
    if a is None:
        return None
    return a.annual_msv, (a.eq_rel_err if a.eq_rel_err is not None else a.rel_err)


def append_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def cmd_run(args) -> None:
    from lunarsim import geometry
    specs = designs()
    t0 = arm_tier(args.tier, "orbit", args.moon_block)
    print(f"tier {t0.name} ({t0.rings}x{t0.azimuth}x{t0.histories}), arms "
          f"{' '.join(args.arms)}, orbit f={args.moon_block:g}, rounds {args.rounds}, "
          f"seed offset {args.seed_offset}, csv {args.csv}")
    for d in args.designs:
        geometry.check_orbit_shape(specs[d])
        for arm in args.arms:
            k = kernel_e(specs[d], t0.phi_mv, arm, args.moon_block)
            ks = "no kernel" if k is None else f"kernel E {k[0]:.1f} mSv/yr"
            print(f"  {d:5s} {arm:7s} {specs[d].areal_density_gcm2():6.1f} g/cm2  {ks}")
    if args.dry_run:
        return
    for d in args.designs:
        for arm in args.arms:
            tier = arm_tier(args.tier, arm, args.moon_block)
            print(f"== {d} ({arm})", flush=True)
            row = wsf.run_one(specs[d], tier, "beam", args.rounds, 0.0, args.seed_offset)
            row.update(design=d, arm=arm,
                       moon_block=args.moon_block if arm == "orbit" else "")
            append_row(args.csv, row)
            print(f"   phantom {row['phantom_msv']:.1f} mSv/yr  skin "
                  f"{row['skin_msv']:.1f}  wall {row['wall_s']:.0f} s", flush=True)
    report(args.csv)


def pooled(path: Path) -> dict:
    """(design, arm) -> pooled dict (last row per design/arm/seed_offset,
    inverse-variance pooled over seed samples)."""
    last = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            last[(r["design"], r["arm"], r["seed_offset"])] = r
    out = {}
    for key in sorted({k[:2] for k in last}):
        rows = [r for k, r in sorted(last.items()) if k[:2] == key]
        p = wsf.pool(rows)
        mb = rows[-1]["moon_block"]
        p.update(n=len(rows), moon_block=float(mb) if mb else 0.0,
                 areal=float(rows[-1]["areal_gcm2"]))
        out[key] = p
    return out


def _ratio(a, ea, b, eb):
    r = a / b
    return r, r * math.hypot(ea, eb)


def report(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"no results yet: {path}")
    from lunarsim import dosimetry
    s = pooled(path)
    specs = designs()
    print("\norbit flood check; E = annual effective dose mSv/yr (phi 400), errors = "
          "dose-equivalent batch SEM, n = pooled seed samples")
    print(f"{'design':6} {'arm':7} {'g/cm2':>6} {'n':>2}  {'flood E':>16} {'skin E':>16} "
          f"{'kernel E':>17} {'flood/kernel':>14}")
    for (d, arm), p in s.items():
        k = kernel_e(specs[d], 400.0, arm, p["moon_block"])
        ks = rs = ""
        if k:
            star = "*" if p["areal"] > KERNEL_TOP_GCM2 else " "
            ks = f"{k[0]:8.1f}{star}+/-{100 * (k[1] or 0):4.1f}%"
            r, er = _ratio(p["phantom_msv"], p["e_ph"], k[0], k[1] or 0.0)
            rs = f"{r:6.3f}+/-{er:.3f}"
        print(f"{d:6} {arm:7} {p['areal']:6.1f} {p['n']:2d}  {p['phantom_msv']:8.1f} +/-"
              f"{100 * p['e_ph']:4.1f}% {p['skin_msv']:8.1f} +/-{100 * p['e_sk']:4.1f}% "
              f"{ks:>17} {rs:>14}")
    for d in sorted({k[0] for k in s}):
        o, q = s.get((d, "orbit")), s.get((d, "surface"))
        if o and q:
            r, er = _ratio(o["phantom_msv"], o["e_ph"], q["phantom_msv"], q["e_ph"])
            rk, erk = _ratio(o["skin_msv"], o["e_sk"], q["skin_msv"], q["e_sk"])
            print(f"{d}: orbit/surface flood  phantom {r:.3f}+/-{er:.3f}  skin "
                  f"{rk:.3f}+/-{erk:.3f}  (2(1-f) = "
                  f"{dosimetry.orbit_sky_factor(o['moon_block']):.4f})")
    print(f"\nsurface GATE_STEP (flood/kernel @19, production) = {SURFACE_GATE_STEP}. "
          "* = kernel beyond its 50 g/cm2 top anchor (extrapolated).")
    print("orbit/surface a little below 2(1-f) is expected: the surface value includes "
          "ground albedo. CANDIDATE: CAL, kernels and flood untouched.")
    return s


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--designs", nargs="*", default=list(DESIGNS), choices=DESIGNS)
    r.add_argument("--moon-block", type=float, default=NRHO_F)
    r.add_argument("--rounds", type=int, default=12)
    r.add_argument("--tier", choices=("quick", "full"), default="full")
    r.add_argument("--seed-offset", type=int, default=0)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--csv", type=Path, default=CSV_DEFAULT)
    r.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    q = sub.add_parser("report")
    q.add_argument("--csv", type=Path, default=CSV_DEFAULT)
    a = p.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a)
    else:
        report(a.csv)


if __name__ == "__main__":
    main()
