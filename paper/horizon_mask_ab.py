#!/usr/bin/env python3
"""GCR horizon mask A/B: open flat plain vs a uniform horizon at alpha = 10/20 deg.

Question: a crater-floor or ridge-flank site sees terrain, not sky, below some
elevation alpha. make_source --horizon (RunTier.horizon_deg) re-spaces the GCR
rings over the open cap only, with the SAME total histories, and the flood
normalisation multiplies by f_open = 1 - sin(alpha), so the number of primaries
per steradian stays at the open-plain value. This harness checks that a masked
flood behaves as that bookkeeping says.

Predictions (written before the run; normal-incidence ray-trace D ~ exp(-x/lambda)
from the phantom centre, lambda = 100/200/400 g/cm2, azimuth-symmetric):
  al19 / al54 dome : masked/open ~= 1 - sin(alpha) = 0.826 (10 deg) / 0.658 (20 deg)
                     (the wall is about equally thick in every direction)
  buried150        : nearer 1 -- grazing rays already cross the >=2 m side berm
                     (printed per lambda by `predict`)
The MC adds what the ray-trace cannot: secondaries, the regolith albedo of the
grazing primaries that the mask removes, and discs that start partly below grade.
NOT modelled (either arm): the rim's own albedo -- the masked number is a slight
under-read for a real crater.

Gauge check (the normalisation trap): the outer gauge is a volume fluence (track
length / volume), so its reading per primary should not depend on direction.
If it does (e.g. low-ring discs that start partly below grade), the masked dose
is off by the factor g = fluence_out(masked) / fluence_out(open) at equal total
primaries. The report prints g and the ratio both raw and gauge-corrected (x g).
|g - 1| < ~2% means the f_open bookkeeping holds.

Arms: horizon 0 / 10 / 20 deg (0 = the shipped default source, byte-identical).
Source mode "auto" = the GUI default: weighted f0.2 for <=100 g/cm2, plain beam
above it. Pass/flag per design and masked arm (pooled, dose-equivalent errors):
  R = E_masked / E_open, z_pred = (R - R_pred) / sigma_R against the ray-trace
  band, z_open = (R - 1) / sigma_R.

TARGET-BLIND (geometry/direction only); CAL 0.94932 untouched.

Usage
-----
  python3 paper/horizon_mask_ab.py predict
  python3 paper/horizon_mask_ab.py run --dry-run
  # PC, in tmux, one design per line:
  .venv/bin/python paper/horizon_mask_ab.py run --designs al19 | tee runs/horizon_al19.log
  .venv/bin/python paper/horizon_mask_ab.py report
Rows are appended after every (design, arm). Last row per (design, sample, arm) wins.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import replace
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for p in (_REPO, _REPO / "paper"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import weighted_source_fom as wsf          # noqa: E402  (designs, run_one, pool)

CSV_DEFAULT = _REPO / "paper" / "horizon_mask_ab.csv"
ARMS = (0.0, 10.0, 20.0)
LAMBDAS = (100.0, 200.0, 400.0)            # g/cm2, as paper/ring_weighting_ab.py
FIELDS = ["design", "areal_gcm2", "horizon_deg", "mode", "tier", "rounds", "wall_s",
          "total_primaries", "phantom_msv", "phantom_rel", "phantom_eq_rel", "skin_msv",
          "skin_rel", "skin_eq_rel", "phantom_mgy_d", "skin_mgy_d", "fluence_out",
          "fluence_in", "seed_offset", "provenance", "utc", "phantom_species"]


# ----------------------------------------------------------------------------
# Ray-trace prediction (laptop, pure geometry)
# ----------------------------------------------------------------------------
def _sphere_exit(h: float, u: tuple, r: float) -> float:
    """Distance from (0, h) along unit u=(s, c) to the sphere |x| = r (h < r)."""
    s, c = u
    b = h * c
    return -b + math.sqrt(b * b - (h * h - r * r))


def _cyl_exit(h: float, u: tuple, r: float, ztop: float) -> float:
    """Distance from (0, h) along upward unit u=(s, c) out of r<=R, z<=ztop."""
    s, c = u
    t_r = r / s if s > 0 else math.inf
    t_z = (ztop - h) / c if c > 0 else math.inf
    return min(t_r, t_z)


def slant_gcm2(spec, theta: float) -> float:
    """Areal density (g/cm2) from the phantom centre out along zenith theta."""
    from lunarsim.spec import MATERIALS
    h = spec.crew_height_cm
    u = (math.sin(theta), math.cos(theta))
    if spec.shape == "dome":
        ri = spec.inner_radius_cm
        out, x = ri, 0.0
        for layer in spec.walls:
            r0, out = out, out + layer.thickness_cm
            x += MATERIALS[layer.material]["density"] * (_sphere_exit(h, u, out)
                                                         - _sphere_exit(h, u, r0))
        return x
    if spec.shape == "buried":
        from lunarsim.geometry import _buried_side_cm
        ri, H = spec.inner_radius_cm, spec.effective_height_cm
        ceil = spec.total_wall_cm
        ro = ri + _buried_side_cm(spec)
        ztop = H + ceil + spec.burial_depth_cm
        path = _cyl_exit(h, u, ro, ztop) - _cyl_exit(h, u, ri, H)
        return MATERIALS["regolith"]["density"] * path      # 1 cm Al ceiling ~ regolith
    raise ValueError(f"no ray-trace for shape {spec.shape!r}")


def predicted_ratio(spec, alpha: float, lam: float, n: int = 4000) -> float:
    """sum over the open cap / sum over the hemisphere of exp(-x/lam) dOmega."""
    tmax = math.pi / 2
    num = den = 0.0
    for k in range(n):
        th = (k + 0.5) * tmax / n
        w = math.exp(-slant_gcm2(spec, th) / lam) * math.sin(th)
        den += w
        if th < math.radians(90.0 - alpha):
            num += w
    return num / den


def prediction_band(spec, alpha: float) -> tuple:
    rs = [predicted_ratio(spec, alpha, lam) for lam in LAMBDAS]
    return min(rs), max(rs), rs


def cmd_predict(args) -> None:
    ds = wsf.designs()
    for n in args.designs or list(ds):
        sp = ds[n]
        print(f"{n:10s} {sp.shape:6s} {sp.areal_density_gcm2():7.2f} g/cm2   slant "
              f"0/60/80 deg = " + "/".join(f"{slant_gcm2(sp, math.radians(t)):.0f}"
                                           for t in (0, 60, 80)) + " g/cm2")
        for a in ARMS[1:]:
            lo, hi, rs = prediction_band(sp, a)
            print(f"    alpha {a:4.0f}  1-sin = {1 - math.sin(math.radians(a)):.3f}   "
                  f"ray-trace " + " / ".join(f"{r:.3f}" for r in rs)
                  + f"  (lambda {'/'.join(f'{l:g}' for l in LAMBDAS)})")


# ----------------------------------------------------------------------------
# PC run
# ----------------------------------------------------------------------------
def mode_for(spec, mode: str) -> str:
    if mode != "auto":
        return mode
    return "f0.2" if spec.areal_density_gcm2() <= 100.0 else "beam"


def append_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def cmd_run(args) -> None:
    from lunarsim.bridge import QUICK_LOOK, FULL_RUN
    base = {"quick": QUICK_LOOK, "full": FULL_RUN}[args.tier]
    ds = wsf.designs()
    names = args.designs or list(ds)
    for n in names:
        if n not in ds:
            raise SystemExit(f"unknown design {n!r}; choose from {list(ds)}")
    print(f"tier {base.name} ({base.rings}x{base.azimuth}x{base.histories}), rounds "
          f"{args.rounds}, seed offset {args.seed_offset}, horizons {args.arms}, "
          f"csv {args.csv}")
    if args.dry_run:
        ms = __import__("make_source")
        for a in args.arms:
            per_ring = [sum(h) for h in ms.ring_histories(base.rings, base.azimuth,
                                                          base.histories, "solidangle", a)]
            zen = [ms.ring_zenith_deg(r, base.rings, a) for r in range(base.rings)]
            print(f"  alpha {a:4.0f}  f_open {ms.open_sky_fraction(a):.4f}  histories/ring "
                  f"{per_ring} (total {sum(per_ring)})  zenith "
                  + "/".join(f"{z:.1f}" for z in zen))
        for n in names:
            print(f"  {n:10s} mode {mode_for(ds[n], args.mode)}")
        cmd_predict(argparse.Namespace(designs=names))
        return
    for n in names:
        mode = mode_for(ds[n], args.mode)
        for a in args.arms:
            tier = replace(base, horizon_deg=float(a))
            print(f"== {n} horizon {a:g} deg ({mode})", flush=True)
            row = wsf.run_one(ds[n], tier, mode, args.rounds, wsf.DEFAULT_MARGIN_CM,
                              args.seed_offset)
            row.update(design=n, horizon_deg=float(a))
            if f"horizon_deg={float(a):g}" not in row["provenance"] and a:
                raise RuntimeError(f"provenance lacks the horizon: {row['provenance']}")
            append_row(args.csv, row)
            print(f"   phantom {row['phantom_msv']:.1f} mSv/yr +/- "
                  f"{100 * float(row['phantom_eq_rel'] or row['phantom_rel']):.1f}%  "
                  f"skin {row['skin_msv']:.1f} +/- "
                  f"{100 * float(row['skin_eq_rel'] or row['skin_rel']):.1f}%  "
                  f"gauge {row['fluence_out']:.4g}  wall {row['wall_s']:.0f} s", flush=True)
    report(args.csv)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def _ratio(a: dict, b: dict, key: str, ekey: str):
    """R = b/a and its 1-sigma, independent samples."""
    r = b[key] / a[key]
    return r, r * math.hypot(a[ekey], b[ekey])


def report(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"no results yet: {path}")
    last = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            last[(r["design"], r["seed_offset"], float(r["horizon_deg"]))] = r
    ds = wsf.designs()
    for d in sorted({k[0] for k in last}):
        print(f"\n== {d}")
        pooled = {}
        for a in sorted({k[2] for k in last if k[0] == d}):
            rows = [r for (dd, _, aa), r in sorted(last.items()) if dd == d and aa == a]
            for r in rows:
                n = wsf._norm(r)
                print(f"  alpha {a:4.0f} s{r['seed_offset']:>6s} {r['mode']:5s} phantom "
                      f"{n['phantom_msv']:7.1f} +/- {100 * n['e_ph']:4.1f}%   skin "
                      f"{n['skin_msv']:7.1f} +/- {100 * n['e_sk']:4.1f}%   gauge "
                      f"{n['fluence_out']:.4g}   wall {n['wall_s']:.0f} s")
            pooled[a] = wsf.pool(rows)
            pooled[a]["n"] = len(rows)
        if 0.0 not in pooled:
            print("  (need the alpha 0 arm for a ratio)")
            continue
        op = pooled[0.0]
        for a in sorted(k for k in pooled if k > 0):
            m = pooled[a]
            fo = 1.0 - math.sin(math.radians(a))
            lo, hi, _ = prediction_band(ds[d], a) if d in ds else (fo, fo, None)
            g = m["fluence_out"] / op["fluence_out"] if op["fluence_out"] else float("nan")
            print(f"  -- alpha {a:g} deg  n={op['n']}/{m['n']}  1-sin {fo:.3f}  ray-trace "
                  f"{lo:.3f}-{hi:.3f}  gauge/primary masked/open g = {g:.4f} "
                  f"(expect 1)")
            for lab, key, ek in (("phantom E", "phantom_msv", "e_ph"),
                                 ("skin E", "skin_msv", "e_sk"),
                                 ("phantom D", "phantom_mgy_d", "phantom_rel"),
                                 ("skin D", "skin_mgy_d", "skin_rel")):
                r, s = _ratio(op, m, key, ek)
                zp = (0.0 if lo <= r <= hi else
                      (r - (lo if r < lo else hi)) / s) if s > 0 else float("nan")
                print(f"     {lab:10s} masked/open = {r:.3f} +/- {s:.3f}  (x g: "
                      f"{r * g:.3f})  z_pred {zp:+.2f}  z_open {(r - 1) / s:+.2f}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--designs", nargs="*")
    r = sub.add_parser("run")
    r.add_argument("--designs", nargs="*", help="subset of al19 al54 buried150 (default all)")
    r.add_argument("--arms", nargs="*", type=float, default=list(ARMS),
                   help="horizon elevations, deg (include 0 for the ratio)")
    r.add_argument("--mode", default="auto", help="auto | beam | f0.2 ...")
    r.add_argument("--rounds", type=int, default=12)
    r.add_argument("--tier", choices=("quick", "full"), default="full")
    r.add_argument("--seed-offset", type=int, default=0)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--csv", type=Path, default=CSV_DEFAULT)
    q = sub.add_parser("report")
    q.add_argument("--csv", type=Path, default=CSV_DEFAULT)
    a = p.parse_args(argv)
    if a.cmd == "predict":
        cmd_predict(a)
    elif a.cmd == "run":
        cmd_run(a)
    else:
        report(a.csv)


if __name__ == "__main__":
    main()
