#!/usr/bin/env python3
"""Figure: skin dose equivalent in a buried habitat vs regolith overburden.

Plots the values of Table 2 in the paper (buried-habitat flood series,
paper/buried_depth_series.py, mare regolith, phi = 400 MV, CAL = 1.0). The
numbers are typed in from the table so the figure and the table cannot drift
apart; if the table changes, change DATA below.

Filled markers with error bars: three seeds, bar = seed spread quoted in the
table (the 55.6 g/cm2 point quotes "1-2 %", plotted at the 2 % upper end).
Open markers: two seeds, no spread quoted.

The dashed guide is a single exponential through the 25 and 500 g/cm2
points (end-to-end attenuation length ~240 g/cm2, as stated in the text).
The data sit above it in the middle because secondary production in the
first metre partly offsets the loss of primaries.

Usage:
    python3 -I paper/plot_buried_depth.py [-o paper/F14_buried_depth.png]
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# overburden g/cm2, approx depth m, skin H mSv/yr, seeds, seed spread (fraction or None)
DATA = [
    (25.0,  0.14, 169.0, 2, None),
    (55.6,  0.30, 152.3, 3, 0.02),
    (100.0, 0.51, 134.1, 2, None),
    (150.0, 0.75, 109.9, 3, 0.039),
    (193.7, 1.00,  93.7, 2, None),
    (300.0, 1.60,  63.3, 2, None),
    (500.0, 2.72,  23.5, 3, 0.025),
]

INK = "#1f2a36"
SERIES = "#2b6cb0"
GUIDE = "#8a94a3"
GRID = "#e3e7ec"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=str(Path(__file__).with_name("F14_buried_depth.png")))
    args = ap.parse_args()

    x = np.array([d[0] for d in DATA])
    m = np.array([d[1] for d in DATA])
    y = np.array([d[2] for d in DATA])

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(6.4, 4.4))

    # end-to-end exponential guide
    lam = (x[-1] - x[0]) / math.log(y[0] / y[-1])
    xg = np.linspace(0, 520, 200)
    ax.plot(xg, y[0] * np.exp(-(xg - x[0]) / lam), "--", color=GUIDE, lw=1.2, zorder=1)
    ax.text(330, y[0] * math.exp(-(330 - x[0]) / lam) * 0.80,
            f"single exponential, λ ≈ {lam:.0f} g cm⁻²", color=GUIDE, fontsize=8.5,
            rotation=-17, ha="center", va="top")

    ax.plot(x, y, "-", color=SERIES, lw=2, zorder=2)
    for xi, yi, n, sp in [(d[0], d[2], d[3], d[4]) for d in DATA]:
        if sp is not None:
            ax.errorbar(xi, yi, yerr=sp * yi, fmt="o", ms=8, color=SERIES, mec=SERIES,
                        mew=2, ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
        else:
            ax.plot(xi, yi, "o", ms=8, mfc="white", mec=SERIES, mew=2, zorder=3)

    # label the two ends only
    ax.annotate(f"{y[0]:.0f}", (x[0], y[0]), textcoords="offset points", xytext=(8, 6),
                fontsize=9, color=INK)
    ax.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), textcoords="offset points", xytext=(-6, -16),
                fontsize=9, color=INK, ha="right")

    ax.set_yscale("log")
    ax.set_ylim(15, 260)
    ax.set_yticks([20, 30, 50, 100, 200])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, 520)
    ax.set_xlabel("Regolith overburden (g cm⁻²)")
    ax.set_ylabel("Skin dose equivalent (mSv yr⁻¹)")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # approximate depth axis (layered densities -> non-linear)
    # run on to the axis limit at the bottom layer's density (1.78 g/cm3): np.interp
    # clamps outside its points, which pinned the end of the top axis at 2.72 m
    xm = np.concatenate(([0.0], x, [520.0]))
    mm = np.concatenate(([0.0], m, [m[-1] + (520.0 - x[-1]) / 1.78 / 100.0]))
    sec = ax.secondary_xaxis("top", functions=(lambda v: np.interp(v, xm, mm),
                                               lambda v: np.interp(v, mm, xm)))
    sec.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5])
    sec.set_xlabel("Approximate depth (m)")

    # marker key, kept small (one series; this explains filled vs open)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="none", ms=7, color=SERIES, mec=SERIES, mew=2,
                label="3 seeds (seed spread 1–4 %, within marker)"),
         Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=SERIES, mew=2,
                label="2 seeds")]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    fig.savefig(Path(args.out).with_suffix(".pdf"))
    print("wrote", args.out, f"(lambda end-to-end {lam:.1f} g/cm2)")


if __name__ == "__main__":
    main()
