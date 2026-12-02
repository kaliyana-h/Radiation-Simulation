#!/usr/bin/env python3
"""How much does the extrapolated <15 MeV part of the K2021 spectra move the SPE dose?

Why. The Koldobskiy et al. 2021 Band fits are valid above 15 MeV; the GUI fold
starts at the depth kernel's first node, 10 MeV, so the 10-15 MeV fluence it folds
is an EXTRAPOLATION of the fit. This harness replaces that slice with bracketing
alternatives and refolds, so the caveat becomes a measured number.

Variants (only 10-15 MeV changes; F(>15 MeV) and everything above are untouched):
  base    shipped: the K2021 fit extrapolated down to 10 MeV
  cut     no protons below 15 MeV (hard lower bound)
  half    extrapolated 10-15 MeV fluence x 0.5
  double  extrapolated 10-15 MeV fluence x 2
  flat    dN/dE held at its 15 MeV value below 15 MeV (no further rise)

Protons below 10 MeV are never folded (kernel floor); they stop in <0.2 g/cm2 Al
and matter only for bare skin, which no habitat design has.

Laptop-only (folds the shipped depth kernel, no TOPAS). Same fold as the GUI:
dosimetry._spe_depth_interp + _spe_fold_loglog, sky fraction 0.5. No CAL; no
external dose enters (target-blind).

  .venv/bin/python paper/spe_lowE_sensitivity.py | tee paper/spe_lowE_sensitivity_report.txt
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lunarsim import dosimetry  # noqa: E402

ms = dosimetry._load_make_source()
E_FIT = ms.K2021_FIT_MIN_MEV            # 15 MeV
EVENTS = ("feb1956", "oct1989", "aug1972")
WALLS = (0.0, 2.0, 5.0, 10.0, 20.0, 54.0, 100.0, 147.5, 200.0)
VARIANTS = ("base", "cut", "half", "double", "flat")
SKY = dosimetry.SPE_SKY_ISOTROPIC
CSV_OUT = HERE / "spe_lowE_sensitivity.csv"


def integral(event: str, variant: str, E: float) -> float:
    """F(>E) [/cm2] of the variant spectrum (differs from K2021 only below 15 MeV)."""
    F = ms.k2021_integral(event, E)
    if E >= E_FIT or variant == "base":
        return F
    F15 = ms.k2021_integral(event, E_FIT)
    if variant == "cut":
        return F15
    if variant == "half":
        return F15 + 0.5 * (F - F15)
    if variant == "double":
        return F15 + 2.0 * (F - F15)
    if variant == "flat":
        return F15 + ms.k2021_dNdE(event, E_FIT) * (E_FIT - E)
    raise ValueError(variant)


def weights(event: str, variant: str, nodes: tuple, m: int = 48) -> tuple:
    """Per node-interval quadrature, identical to dosimetry._spe_loglog_weights
    (model "k2021") but with the variant's F(>E)."""
    out = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        g = [a * (b / a) ** (k / m) for k in range(m + 1)]
        F = [integral(event, variant, x) for x in g]
        out.append(tuple((math.log(math.sqrt(g[k] * g[k + 1]) / a) / math.log(b / a),
                          F[k] - F[k + 1]) for k in range(m)))
    return tuple(out)


def fold(event: str, variant: str, wall: float) -> dict:
    """{'skin': mSv, 'deep': mSv} NASA dose-equivalent at `wall` g/cm2 Al, sky 0.5."""
    K = dosimetry._load_spe_depth_kernel()
    nodes = tuple(K["meta"]["nodes_mev"])
    W = weights(event, variant, nodes)
    # fold, then interpolate in depth: the GUI fold (dosimetry.fold_spe)
    return dosimetry._spe_depth_interp(K, wall, lambda point: {
        o: SKY * 1e3 * dosimetry._spe_fold_loglog(point["R"][o]["N"],
                                                  point["Rsem"][o]["N"], W)[0]
        for o in ("skin", "deep")})


def run() -> list:
    rows = []
    for ev in EVENTS:
        for w in WALLS:
            base = fold(ev, "base", w)
            for v in VARIANTS:
                r = base if v == "base" else fold(ev, v, w)
                rows.append({"event": ev, "wall_gcm2": w, "variant": v,
                             "skin_N_mSv": r["skin"], "bfo_N_mSv": r["deep"],
                             "skin_ratio": r["skin"] / base["skin"],
                             "bfo_ratio": r["deep"] / base["deep"]})
    return rows


def main() -> int:
    rows = run()
    with CSV_OUT.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("SPE dose sensitivity to the extrapolated 10-15 MeV K2021 fluence")
    print(f"NASA dose-equivalent, Al depth kernel, sky {SKY}; ratio = variant / shipped")
    for ev in EVENTS:
        F10, F15 = ms.k2021_integral(ev, 10.0), ms.k2021_integral(ev, E_FIT)
        flat = ms.k2021_dNdE(ev, E_FIT) * (E_FIT - 10.0)
        print(f"\n== {ev}: 10-15 MeV = {(F10 - F15) / F10:.0%} of the >10 MeV fluence "
              f"(flat variant keeps {flat / (F10 - F15):.0%} of it)")
        print("   wall    shipped skin / BFO      skin ratio: cut  half double  flat"
              "     BFO ratio: cut  half double  flat")
        for w in WALLS:
            sel = {r["variant"]: r for r in rows if r["event"] == ev and r["wall_gcm2"] == w}
            b = sel["base"]
            sk = "  ".join(f"{sel[v]['skin_ratio']:5.3f}" for v in VARIANTS[1:])
            bf = "  ".join(f"{sel[v]['bfo_ratio']:5.3f}" for v in VARIANTS[1:])
            print(f"  {w:5g}  {b['skin_N_mSv']:9.4g} / {b['bfo_N_mSv']:<9.4g}"
                  f"        {sk}            {bf}")
    worst = max((r for r in rows if r["wall_gcm2"] >= 20.0),
                key=lambda r: max(abs(r["skin_ratio"] - 1), abs(r["bfo_ratio"] - 1)))
    print(f"\nlargest shift at walls >= 20 g/cm2: {worst['event']} {worst['variant']} @ "
          f"{worst['wall_gcm2']:g}: skin x{worst['skin_ratio']:.3f}, "
          f"BFO x{worst['bfo_ratio']:.3f}")
    print(f"CSV: {CSV_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
