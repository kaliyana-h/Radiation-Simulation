#!/usr/bin/env python3
"""SPE spectral-model comparison: legacy King spectra vs shipped Koldobskiy et al. 2021.

Why. Until 2026-11-29 the GUI folded each SPE design event as a King-type
exponential in rigidity, dN/dR ~ exp(-R/R0), scaled to the event's phi(>30 MeV)
anchor (make_source.SPE_EVENTS, now LEGACY). An integral-fluence check found that the
King Feb-1956 spectrum has a much softer high-energy tail than the Koldobskiy et al.
2021 (K2021) reconstruction: about 0.74x at >430 MeV and 0.18x at >1 GeV. Behind
thick walls, those are the protons that set the dose. This script measured what the
spectral choice does to the folded dose at every kernel depth; on that evidence K2021
was ADOPTED as the shipped spectrum (2026-11-29). It is kept as the record of the
switch: the K2021 side IS the GUI fold (make_source.k2021_*, dosimetry fold weights).

K2021 = Koldobskiy, Raukunen, Vainio, Kovaltsov & Usoskin (2021), A&A 647, A132,
arXiv:2101.10234. It gives the event-integrated OMNIDIRECTIONAL free-space proton
fluence (/cm2) for GLE events as a modified Band function in rigidity R [GV]
(their Eqs 1-3, Table 2):
    F(>R) = J1 R^-g1 exp(-R/R1)                  R <  Rb
    F(>R) = J2 R^-g2 exp(-R/R2)                  R >= Rb
    g0 = g2 - g1,  R0 = R1 R2/(R2 - R1),  Rb = g0 R0,  J1 = J2 Rb^-g0 exp(g0)
R2 = "+inf" (Table 2: >100 GV) means there is no exponential above the break.

Event mapping (a GUI design event is a whole episode):
    feb1956 = GLE 5;   aug1972 = GLE 24 + GLE 25;   oct1989 = GLE 43 + 44 + 45.
K2021 fit R > 168 MV (T > 15 MeV) only. Below 15 MeV the Band form is
extrapolated. That band sits inside the kernel's first node interval (10-15 MeV),
which matters only for the skin behind walls thinner than ~1 g/cm2.

Method. The SAME depth kernel (lunarsim/data/spe_proton_kernel_depth.json), the SAME
log-log node interpolation and the SAME sky fraction are used for both spectra. Only
the spectrum changes, so ratios are independent of the sky fraction and of any
kernel normalisation. The kernel stops at 20 GeV. K2021 fluence above 20 GeV is
printed but not folded, and the King spectrum is also truncated there.

REPORT ONLY. CAL is not involved. No dose
measurement enters: K2021 is a fluence reconstruction from neutron monitors and
spacecraft data, so it is an INPUT-spectrum alternative, not a dose target.

Usage (laptop, no TOPAS):
  .venv/bin/python paper/spe_k2021_compare.py | tee paper/spe_k2021_compare_report.txt
  .venv/bin/python paper/spe_k2021_compare.py --csv paper/spe_k2021_compare.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import make_source as ms
from lunarsim import dosimetry

MP_MEV = 938.272

# The shipped K2021 implementation lives in make_source (single source of truth).
K2021_GLE = ms.K2021_GLE          # Table 2: (g1, R1, J2, g2, R2, Rb_print, Delta %)
EVENT_GLES = ms.SPE_EVENT_GLES
K2021_FIT_MIN_MEV = ms.K2021_FIT_MIN_MEV
band_params = ms.k2021_band_params
band_integral = ms.k2021_gle_integral
k2021_integral = ms.k2021_integral
k2021_delta = ms.k2021_fit_accuracy
DEPTHS_EXTRA = (54.0, 147.5)      # the 54 g/cm2 Al reference and the cal dome
SHELLS = ("skin", "deep")         # deep = BFO
INTEGRAL_THRESHOLDS = (10.0, 30.0, 100.0, 430.0, 1000.0, 2000.0, 20000.0)


def rigidity_gv(t_mev: float) -> float:
    return math.sqrt(t_mev * (t_mev + 2.0 * MP_MEV)) / 1000.0


def king_integral(event: str, t_mev: float, hi: float = 1.0e5, n: int = 4000) -> float:
    """Legacy King spectrum fluence above t_mev [/cm2] (old GUI scale)."""
    r0 = ms.SPE_EVENTS[event][0]
    scale = dosimetry._spe_scale(event, r0, None)
    g = [t_mev * (hi / t_mev) ** (i / (n - 1)) for i in range(n)]
    f = [dosimetry._spe_dNdE(e, r0, None) for e in g]
    return scale * sum(0.5 * (f[i] + f[i + 1]) * (g[i + 1] - g[i]) for i in range(n - 1))


def k2021_weights(event: str, nodes: tuple) -> tuple:
    """Shipped GUI fold weights (exact K2021 sub-interval fluence differences)."""
    return dosimetry._spe_loglog_weights(event, None, None, nodes, model="k2021")


def king_weights(event: str, nodes: tuple) -> tuple:
    return dosimetry._spe_loglog_weights(event, float(ms.SPE_EVENTS[event][0]), None,
                                         nodes, model="king")


def fold(point: dict, weights: tuple, sky: float) -> dict:
    """{shell: {q: (dose, sem)}} for q in D, N (Gy / Sv), times the sky fraction."""
    out = {}
    for shell in SHELLS:
        out[shell] = {}
        for q in ("D", "N"):
            v, s = dosimetry._spe_fold_loglog(point["R"][shell][q],
                                              point["Rsem"][shell][q], weights)
            out[shell][q] = (sky * v, sky * s)
    return out


def share_above(point: dict, weights: tuple, nodes: tuple, shell: str, q: str,
                e_cut: float) -> float:
    """Fraction of the folded dose from node intervals starting at >= e_cut."""
    tot, _ = dosimetry._spe_fold_loglog(point["R"][shell][q], point["Rsem"][shell][q], weights)
    w_hi = tuple(w if a >= e_cut else tuple((t, 0.0) for t, _ in w)
                 for a, w in zip(nodes[:-1], weights))
    hi, _ = dosimetry._spe_fold_loglog(point["R"][shell][q], point["Rsem"][shell][q], w_hi)
    return hi / tot if tot > 0 else float("nan")


def compare(sky: float = dosimetry.SPE_SKY_ISOTROPIC) -> list:
    """One row per (event, depth): legacy King and shipped K2021 skin/BFO D and N, ratios, and
    the share of each fold coming from protons >= 430 MeV."""
    K = dosimetry._load_spe_depth_kernel()
    nodes = tuple(K["meta"]["nodes_mev"])
    depths = sorted({p["wall_gcm2"] for p in K["H"]["points"]} | set(DEPTHS_EXTRA))
    rows = []
    for ev in ("feb1956", "oct1989", "aug1972"):
        ws, wk = king_weights(ev, nodes), k2021_weights(ev, nodes)
        for d in depths:
            pt = dosimetry._spe_depth_point(K, d)
            # fold, then interpolate in depth: the GUI fold (dosimetry.fold_spe)
            fs = dosimetry._spe_depth_interp(K, d, lambda p: fold(p, ws, sky))
            fk = dosimetry._spe_depth_interp(K, d, lambda p: fold(p, wk, sky))
            row = {"event": ev, "depth_gcm2": d, "sky": sky}
            for sh in SHELLS:
                for q in ("D", "N"):
                    s, k = fs[sh][q][0], fk[sh][q][0]
                    row[f"{sh}_{q}_king"] = s
                    row[f"{sh}_{q}_k2021"] = k
                    row[f"{sh}_{q}_ratio"] = k / s if s > 0 else float("nan")
                    row[f"{sh}_{q}_ratio_mcrel"] = math.hypot(
                        fs[sh][q][1] / s if s else 0.0, fk[sh][q][1] / k if k else 0.0)
            row["deep_N_hi430_king"] = share_above(pt, ws, nodes, "deep", "N", 430.0)
            row["deep_N_hi430_k2021"] = share_above(pt, wk, nodes, "deep", "N", 430.0)
            rows.append(row)
    return rows


def _g(x: float) -> str:
    return f"{x:.4g}"


def report(rows: list) -> None:
    K = dosimetry._load_spe_depth_kernel()
    nodes = K["meta"]["nodes_mev"]
    print("SPE spectral model: legacy King exp-in-rigidity vs SHIPPED Koldobskiy et al. 2021 MBF")
    print(f"kernel {Path(dosimetry._SPE_DEPTH_KERNEL_PATH).name}: "
          f"{len(K['H']['points'])} depths, {len(nodes)} nodes {nodes[0]:g}-{nodes[-1]:g} MeV")
    print(f"sky fraction {rows[0]['sky']:g} (GUI default); every ratio is sky-independent")
    print("K2021 ADOPTED as the shipped spectrum 2026-11-29 (K2021 columns = GUI fold); CAL unchanged")
    print()
    print("Integral omnidirectional fluence F(>E) [/cm2], K2021 (shipped) vs King (legacy)")
    hdr = "".join(f"{'>' + format(t, 'g'):>11}" for t in INTEGRAL_THRESHOLDS)
    for ev in ("feb1956", "oct1989", "aug1972"):
        gles = "+".join(str(g) for g in EVENT_GLES[ev])
        print(f"  {ev} (GLE {gles}, fit accuracy Delta <= {k2021_delta(ev):g}%)"
              f"            MeV{hdr}")
        k = [k2021_integral(ev, t) for t in INTEGRAL_THRESHOLDS]
        s = [king_integral(ev, t) for t in INTEGRAL_THRESHOLDS]
        print("    K2021              " + "".join(f"{x:11.3g}" for x in k))
        print("    King (legacy)      " + "".join(f"{x:11.3g}" for x in s))
        print("    K2021/King         " + "".join(
            f"{(a / b if b > 0 else float('inf')):11.3g}" for a, b in zip(k, s)))
        print(f"    K2021 share of >10 MeV fluence below the {K2021_FIT_MIN_MEV:g} MeV fit"
              f" limit (extrapolated): "
              f"{(k[0] - k2021_integral(ev, K2021_FIT_MIN_MEV)) / k[0]:.1%}")
    print()
    for ev in ("feb1956", "oct1989", "aug1972"):
        sub = [r for r in rows if r["event"] == ev]
        print(f"== {ev}: dose K2021 / King (MC rel. error of the ratio in brackets)")
        print("   wall  skin D       King     K2021   ratio |  BFO D       King     K2021"
              "   ratio |  BFO N       King     K2021   ratio [mc]    | BFO N share >=430 MeV")
        print("  g/cm2                mGy       mGy         |              mGy       mGy"
              "         |              mSv       mSv                 |  King     K2021")
        for r in sub:
            def c(sh, q, f=1e3):
                return (f" {r[f'{sh}_{q}_king'] * f:9.4g} {r[f'{sh}_{q}_k2021'] * f:9.4g}"
                        f"{r[f'{sh}_{q}_ratio']:8.3f}")
            print(f"  {r['depth_gcm2']:5g}        {c('skin', 'D')} |        {c('deep', 'D')} |"
                  f"        {c('deep', 'N')} [{r['deep_N_ratio_mcrel']:.3f}] |"
                  f"  {r['deep_N_hi430_king']:6.1%} {r['deep_N_hi430_k2021']:6.1%}")
        print()
    print("Reading: ratio > 1 = the legacy King spectrum UNDERSTATED the dose "
          "relative to the shipped K2021 at that depth.")
    print("K2021 Delta is the fit's quoted accuracy per GLE (Table 2), not a "
          "propagated dose error.")


def write_csv(rows: list, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sky", type=float, default=dosimetry.SPE_SKY_ISOTROPIC)
    ap.add_argument("--csv", type=Path, default=None, help="also write the rows here")
    a = ap.parse_args(argv)
    rows = compare(a.sky)
    report(rows)
    if a.csv:
        write_csv(rows, a.csv)
        print(f"wrote {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
