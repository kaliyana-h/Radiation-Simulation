#!/usr/bin/env python3
"""Basal-layer probe: is the EVA-suit most-exposed skin factor an energy-grid artefact?

Why. The shipped SKIN_MAX_FACTOR (paper/spe_skin_cap.py, PC run aa47d2b) gives the
EVA suit (0.25 g/cm2 laminate) a basal factor of 8.17 for Aug-72, against 4.09
for bare Al, while the 0-5 mm cap is the same in both (2.87 vs 2.69). Against Wilson et al.
2006 (NTRS 20060046504, Table 4) the suit's most-exposed skin then reads 2.0x NASA,
while Al from 1 to 10 g/cm2 reads 0.65-0.77x. The likely cause is the response
of a 50 um layer behind the suit. It is a Bragg spike only ~0.2 MeV wide in proton
energy, near 15 MeV. The kernel samples it at nodes 10/15/20 MeV and interpolates
between them, linearly from a zero at 10 MeV. On the shipped data the 10-15 MeV interval
alone carries 24% of the Aug-72 suit basal dose. Bare Al never sees this: its
basal threshold (~1.5 MeV) lies below the 10 MeV kernel floor.

What it does. It runs the same r15 phantom and ring sources as spe_skin_cap.py,
at the EVA suit 0.25 and at Al 0.25/0.5/1.0 g/cm2 (the same areal density as the
suit, then up to Wilson's 1 g/cm2 pressure vessel). Two changes:
  * a finer radial split of the skin shell: 0-10-25-50 um (epidermis),
    50-75-100 um (basal), 0.1-0.2-0.5-5 mm, in the same four zenith bands;
  * besides the 31 mono-energetic production nodes, 10-40 MeV is covered by 36
    contiguous energy BINS (ratio 4**(1/36) ~ 1.039), each sampled uniformly in E
    by a TOPAS "Continuous" spectrum. A bin run measures the bin-AVERAGED
    response, so a narrow Bragg spike is integrated rather than hit or missed.
Two folds are compared on the same batch:
  node = the production log-log node fold (reproduces the shipped method);
  bin  = sum over bins of K2021 fluence x bin-mean response (10-40 MeV), plus
         the log-log node fold above 40 MeV.
The within-bin K2021 slope is ignored in the bin fold. That is worth ~+-5% on a bin
that holds a spike, and it averages out on smooth parts. The method the
node-vs-bin difference is meant to expose is 25-100%.

The spectrum sampling is checked first (`spectrum-smoke` / `spectrum-check`). The TOPAS
guide documents only the syntax, not whether the points are a piecewise-linear density
or a histogram (topas.readthedocs.io parameters/source/beam). Equal weights on equally
spaced points are uniform under either reading. The smoke run then confirms it from a
phase space before the batch is spent.

TARGET-BLIND: nothing is fitted and nothing feeds SKIN_MAX_FACTOR. The Wilson column
is printed for comparison only. Whether to change the shipped suit factor is the user's call.

Usage (PC, from ~/topas):  bash paper/run_spe_basal_probe.sh

Second set ("al", 2026-12-09). The thin set found bin/node 0.69-0.85 on the basal
factor at every point, from the log-log / linear-from-zero interpolation across the
range threshold, not a basal spike. The shipped Al factors (0/2/5/10/20 g/cm2) came
from the same node fold and their thresholds (41-149 MeV at 2-20) lie above 40 MeV.
`--set al` reruns those five walls. Each gets its own bin window, bounded by production
nodes: lo = the node at or below max(10, E_thr50/2), hi = the node at or above
max(40, 2 E_thr100). Bins have the same log width as the thin set (~3.9%). The bin fold
is then node fold below lo, bins lo-hi, and node fold above hi. Below lo,
primaries cannot reach the skin, so the response is small and smooth there.
Usage: bash paper/run_spe_basal_probe_al.sh

Third set ("poly", 2026-12-09). Polyethylene walls have no measured most-exposed
factor, so dosimetry judges their skin on the body average, about 2x below the
most-exposed value an Al wall of the same areal density gets. `--set poly` measures
0.5/1/2/5/10/20 g/cm2 CH2 (the poly kernel grid up to 20; bare 0 is material-free and
is the Al 0 row). Same windows rule as "al", so 10-50 ... 85-420 MeV. 3480 runs.
Usage: bash paper/run_spe_basal_probe_poly.sh
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lunarsim.kernel_gen import config, generate  # noqa: E402

_spec = importlib.util.spec_from_file_location("spe_skin_cap_basalprobe",
                                               HERE / "spe_skin_cap.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)
sdk = sc.sdk

POINTS = [("evasuit", 0.25), ("aluminium", 0.25), ("aluminium", 0.5),
          ("aluminium", 1.0)]
# (name, depth_in_cm, depth_out_cm); tiles the 0-0.5 cm skin shell.
# Every boundary is a whole multiple of 0.0005 cm, so the .4f RMin/RMax text is exact.
FINE_LAYERS = [("epi0", 0.0, 0.0010), ("epi1", 0.0010, 0.0025), ("epi2", 0.0025, 0.0050),
               ("bas0", 0.0050, 0.0075), ("bas1", 0.0075, 0.0100),
               ("der0", 0.0100, 0.0200), ("der1", 0.0200, 0.0500), ("der2", 0.0500, 0.5)]
BASAL = ("bas0", "bas1")                 # = spe_skin_cap's 50-100 um "basal" layer
BIN_LO, BIN_HI, N_BINS = 10.0, 40.0, 36
SPEC_POINTS = 5                          # equally spaced, equal weights -> uniform
# TOPAS "Continuous" is a piecewise-linear density that also ramps up from (0 MeV, 0)
# to the first point: PC smoke 2026-12-09 put 2880/20000 = 1/7 below 10 MeV for
# 10..40 MeV equal weights, the triangle 0-10 under weight 1 (area 5 of 35); bins
# 15-40 held 2854 avg vs 2857 for that reading (2667 if it were a histogram). A
# zero-weight point SPEC_EPS below lo removes the ramp; its own sliver is 1 keV wide.
SPEC_EPS = 1e-3                          # MeV
EVENTS = ("feb1956", "oct1989", "aug1972")
# Wilson et al. 2006 Table 4, Aug-72 CAM skin, free space cSv/100 / 2 (their lunar rule).
# Report-only: never fitted to.
WILSON_LUNAR_SKIN = {("evasuit", 0.25): 46.75, ("aluminium", 1.0): 17.8,
                     ("aluminium", 5.0): 2.1, ("aluminium", 10.0): 0.55}
GUI_SKY, Q_SKIN = 0.5, 1.5               # production sky fraction; mGy-Eq RBE for skin
# Probe sets: "thin" = the first PC run (7240229), fixed 10-40 MeV window;
# "al" = the shipped SKIN_MAX_FACTOR aluminium walls, per-point windows (bin_window).
AL_POINTS = [("aluminium", 0.0), ("aluminium", 2.0), ("aluminium", 5.0),
             ("aluminium", 10.0), ("aluminium", 20.0)]
POLY_POINTS = [("polyethylene", w) for w in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)]
SETS = {"thin": POINTS, "al": AL_POINTS, "poly": POLY_POINTS}
BIN_RATIO = (BIN_HI / BIN_LO) ** (1.0 / N_BINS)   # one bin's width, kept in every window
DEST = HERE / "spe_skin_basal_probe.json"
REPORT = HERE / "spe_skin_basal_probe_report.txt"
DEST_AL = HERE / "spe_skin_basal_probe_al.json"
REPORT_AL = HERE / "spe_skin_basal_probe_al_report.txt"
DEST_POLY = HERE / "spe_skin_basal_probe_poly.json"
REPORT_POLY = HERE / "spe_skin_basal_probe_poly_report.txt"
SMOKE_RANGE = (10.0, 40.0)
SMOKE_HIST = 20000


def bin_edges(lo: float = BIN_LO, hi: float = BIN_HI, n=None) -> list:
    """Geometric bin edges lo..hi; n defaults to the thin-set bin width."""
    if n is None:
        n = max(1, round(math.log(hi / lo) / math.log(BIN_RATIO)))
    r = (hi / lo) ** (1.0 / n)
    e = [lo * r ** k for k in range(n + 1)]
    e[0], e[-1] = lo, hi
    return e


def bin_window(material: str, wall: float, probe_set: str = "thin") -> tuple:
    """(lo, hi) MeV of the bin window, both production nodes. Thin set: 10-40;
    "al" and "poly" sets: per wall, spanning its basal range threshold."""
    if probe_set == "thin":
        return BIN_LO, BIN_HI
    t50 = basal_threshold_mev(material, wall, 0.005) if wall > 0 else 0.0
    t100 = basal_threshold_mev(material, wall, 0.010) if wall > 0 else 0.0
    nodes = sdk.NODES_MEV
    lo = max(e for e in nodes if e <= max(BIN_LO, 0.5 * t50) + 1e-9)
    hi = min(e for e in nodes if e >= max(BIN_HI, 2.0 * t100) - 1e-9)
    return lo, hi


def point_edges(material: str, wall: float, probe_set: str = "thin") -> list:
    if probe_set == "thin":
        return bin_edges()
    return bin_edges(*bin_window(material, wall, probe_set))


def hi_nodes() -> list:
    """Production nodes from BIN_HI up (the shared log-log part of the bin fold)."""
    ns = [e for e in sdk.NODES_MEV if e >= BIN_HI - 1e-9]
    assert abs(ns[0] - BIN_HI) < 1e-9, "BIN_HI must be a production node"
    return ns


def spectrum_lines(tag: str, lo: float, hi: float) -> list:
    """Uniform-in-E TOPAS Continuous spectrum on [lo, hi] (no BeamEnergy lines).
    Leading (lo - SPEC_EPS, 0) point kills TOPAS's implicit ramp from 0 MeV."""
    vals = [lo - SPEC_EPS] + [lo + (hi - lo) * k / (SPEC_POINTS - 1)
                              for k in range(SPEC_POINTS)]
    w = ["0"] + ["1"] * SPEC_POINTS
    return [f's:So/{tag}/BeamEnergySpectrumType    = "Continuous"',
            f"dv:So/{tag}/BeamEnergySpectrumValues  = {len(vals)} "
            + " ".join(f"{v:.7g}" for v in vals) + " MeV",
            f"uv:So/{tag}/BeamEnergySpectrumWeights = {len(w)} " + " ".join(w)]


def _to_spectrum(text: str, lo: float, hi: float) -> str:
    """Swap every ring source's mono BeamEnergy/BeamEnergySpread for the bin spectrum."""
    out, n = [], 0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("d:So/K") and "/BeamEnergy " in s:
            tag = s.split("/")[1]
            out.extend(spectrum_lines(tag, lo, hi))
            n += 1
            continue
        if s.startswith("u:So/K") and "/BeamEnergySpread" in s:
            continue
        out.append(line)
    if n != len(sdk.templates._ring_directions()):
        raise RuntimeError(f"replaced {n} beam energies, expected one per ring source")
    return "\n".join(out) + "\n"


def build_param_file(material: str, wall: float, kind: str, idx: int, seed: int,
                     threads: int = 1, edges=None) -> str:
    """kind 'node': production mono node idx; 'bin': uniform bin idx of edges
    (default: the thin-set bin_edges())."""
    if kind == "node":
        return sc.build_param_file(material, wall, sdk.NODES_MEV[idx], seed, threads,
                                   layers=FINE_LAYERS)
    if kind != "bin":
        raise ValueError(kind)
    e = bin_edges() if edges is None else edges
    lo, hi = e[idx], e[idx + 1]
    text = sc.build_param_file(material, wall, math.sqrt(lo * hi), seed, threads,
                               layers=FINE_LAYERS)
    text = text.replace(f"#   proton E={math.sqrt(lo * hi):g} MeV",
                        f"#   proton E uniform {lo:.4g}-{hi:.4g} MeV (bin {idx})")
    return _to_spectrum(text, lo, hi)


def run_name(material: str, wall: float, kind: str, idx: int, seed: int) -> str:
    return f"basal_{material}_w{wall:g}_{kind}{idx}_s{seed}"


def _pkey(material: str, wall: float) -> str:
    return f"{material}|{float(wall):g}"


def manifest_edges(man: dict, material: str, wall: float) -> list:
    """Bin edges of one point (per-point in the al set, shared in the thin set)."""
    pe = man.get("point_edges_mev")
    return pe[_pkey(material, wall)] if pe else man["bin_edges_mev"]


def emit(out: Path, points=None, seeds: int = sdk.SEEDS, threads: int = 1,
         probe_set: str = "thin") -> int:
    points = SETS[probe_set] if points is None else points
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    edges = {_pkey(m, w): point_edges(m, w, probe_set) for m, w in points}
    man = {"harness": "spe_skin_basal_probe", "probe_set": probe_set,
           "points": [[m, float(w)] for m, w in points],
           "nodes_mev": [float(e) for e in sdk.NODES_MEV],
           "seeds": seeds, "layers": FINE_LAYERS, "zenith_bands": sc.ZENITH_BANDS,
           "runs": []}
    if probe_set == "thin":
        man["bin_edges_mev"] = bin_edges()      # byte-compatible with the 7240229 batch
    else:
        man["point_edges_mev"] = edges
    nbins = 0
    for m, w in points:
        e = edges[_pkey(m, w)]
        nbins += len(e) - 1
        for kind, n in (("node", len(sdk.NODES_MEV)), ("bin", len(e) - 1)):
            for j in range(n):
                for s in range(1, seeds + 1):
                    rn = run_name(m, w, kind, j, s)
                    (runs / rn).mkdir(exist_ok=True)
                    (runs / rn / "run.txt").write_text(
                        build_param_file(m, w, kind, j, s, threads, edges=e))
                    man["runs"].append({"name": rn, "material": m, "wall_gcm2": float(w),
                                        "kind": kind, "idx": j, "seed": s})
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    generate._write_runner(out)
    print(f"{len(man['runs'])} runs ({len(points)} points x {len(sdk.NODES_MEV)} nodes + "
          f"{nbins} bins in all, x {seeds} seeds; set {probe_set}) -> {out}")
    return len(man["runs"])


def skin_volumes() -> list:
    return [v[0] for v in sc.subvolumes(FINE_LAYERS)]


def collect(out: Path, dest: Path = DEST) -> dict:
    man = json.loads((out / "manifest.json").read_text())
    if man.get("harness") != "spe_skin_basal_probe":
        raise SystemExit(f"{out}: not a spe_skin_basal_probe batch")
    seeds = man["seeds"]
    vols = skin_volumes()
    pts = []
    for m, w in man["points"]:
        edges = manifest_edges(man, m, w)
        nn = {"node": len(man["nodes_mev"]), "bin": len(edges) - 1}
        phi = sc._phi(m, w)
        R = {kind: {v: {q: [[0.0] * nn[kind] for _ in range(seeds)] for q in ("D", "N")}
                    for v in vols} for kind in nn}
        for kind in nn:
            for j in range(nn[kind]):
                for s in range(1, seeds + 1):
                    d = out / "runs" / run_name(m, w, kind, j, s)
                    for v in vols:
                        for q in ("D", "N"):
                            f = d / f"{sdk.csv_name(v, q)}.csv"
                            val = generate._read_scalar_csv(f) if f.exists() else None
                            if val is None:
                                raise SystemExit(f"missing/unreadable scorer output {f}")
                            R[kind][v][q][s - 1][j] = val / phi
        pts.append({"material": m, "wall_gcm2": w, "phi_ff_cm2": phi,
                    "bin_edges_mev": edges, "R_node": R["node"], "R_bin": R["bin"]})
    K = {"meta": {"harness": "paper/spe_skin_basal_probe.py",
                  "probe_set": man.get("probe_set", "thin"),
                  "nodes_mev": man["nodes_mev"], "bin_edges_mev": man.get("bin_edges_mev"),
                  "seeds": seeds, "layers": man["layers"],
                  "units": "Gy cm^2 per free-field fluence",
                  "provenance": generate._provenance()},
         "points": pts}
    dest.write_text(json.dumps(K))
    print(f"collected {len(pts)} points -> {dest}")
    return K


# --------------------------------------------------------------------------
# folds + ratios
# --------------------------------------------------------------------------
def _mean_R(Rk: dict, seeds_used: list) -> dict:
    return {v: {q: [statistics.fmean(Rq[q][s][j] for s in seeds_used)
                    for j in range(len(Rq[q][0]))] for q in Rq} for v, Rq in Rk.items()}


def fold_node(p: dict, nodes: list, ev: str, seeds_used: list) -> dict:
    """Production method: log-log node fold over all mono nodes (sky 1)."""
    return sdk.fold_loglog({"R": _mean_R(p["R_node"], seeds_used)},
                           sdk.loglog_weights(ev, nodes), sky=1.0)


def _node_index(nodes: list, e: float) -> int:
    j = next((j for j, x in enumerate(nodes) if abs(x - e) < 1e-9), None)
    if j is None:
        raise ValueError(f"bin window edge {e:g} MeV is not a production node")
    return j


def fold_bin(p: dict, nodes: list, edges: list, ev: str, seeds_used: list) -> dict:
    """Node fold below edges[0], bin-mean response x K2021 bin fluence over the
    window, node fold above edges[-1]."""
    jlo, jhi = _node_index(nodes, edges[0]), _node_index(nodes, edges[-1])
    Rn_all = _mean_R(p["R_node"], seeds_used)

    def part(a, b):
        if b - a < 1:
            return None
        Rn = {v: {q: r[a:b + 1] for q, r in Rq.items()} for v, Rq in Rn_all.items()}
        return sdk.fold_loglog({"R": Rn}, sdk.loglog_weights(ev, nodes[a:b + 1]), sky=1.0)

    lower, upper = part(0, jlo), part(jhi, len(nodes) - 1)
    phi = sdk._k2021_bins(ev, edges)
    Rb = _mean_R(p["R_bin"], seeds_used)
    return {v: {q: ((lower[v][q] if lower else 0.0) + (upper[v][q] if upper else 0.0)
                    + sum(f * r for f, r in zip(phi, Rb[v][q]))) for q in Rq}
            for v, Rq in Rb.items()}


def ratios(dose: dict, q: str = "D") -> dict:
    """Body-averaged skin (absolute) and cap-band ratios to it, on FINE_LAYERS."""
    sv = sc.subvolumes(FINE_LAYERS)
    m = {n: sc.mass(a, b, t0, t1) for n, a, b, t0, t1 in sv}
    avg = sum(m[n] * dose[n][q] for n in m) / sum(m.values())

    def group(names):
        return sum(m[n] * dose[n][q] for n in names) / sum(m[n] for n in names)

    cap = f"_z{sc.CAP_BAND}"
    out = {"avg": avg,
           "cap": group([n for n in m if n.endswith(cap)]) / avg,
           "basal_cap": group([f"skin_{b}{cap}" for b in BASAL]) / avg}
    for ln, *_ in FINE_LAYERS:
        out[ln] = group([f"skin_{ln}{cap}"]) / avg
    return out


def analyse(K: dict, events=EVENTS) -> dict:
    nodes = K["meta"]["nodes_mev"]
    seeds = K["meta"]["seeds"]
    allr = list(range(seeds))
    res = {}
    for ev in events:
        rows = []
        for p in K["points"]:
            edges = p.get("bin_edges_mev") or K["meta"]["bin_edges_mev"]

            def both(used):
                return {"node": ratios(fold_node(p, nodes, ev, used)),
                        "bin": ratios(fold_bin(p, nodes, edges, ev, used))}
            full = both(allr)
            jk = [both([s for s in allr if s != k]) for k in allr]
            err = {}
            for meth in ("node", "bin"):
                err[meth] = {}
                for key in full[meth]:
                    xs = [r[meth][key] for r in jk]
                    mu = statistics.fmean(xs)
                    err[meth][key] = (math.sqrt((seeds - 1) / seeds
                                                * sum((x - mu) ** 2 for x in xs))
                                      if seeds > 1 else 0.0)
            # paired bin/node ratio of the basal factor (shared high-E runs cancel)
            rr = [r["bin"]["basal_cap"] / r["node"]["basal_cap"] for r in jk]
            mu = statistics.fmean(rr)
            r_err = (math.sqrt((seeds - 1) / seeds * sum((x - mu) ** 2 for x in rr))
                     if seeds > 1 else 0.0)
            rows.append({"material": p["material"], "wall_gcm2": p["wall_gcm2"],
                         "window_mev": (edges[0], edges[-1]), "n_bins": len(edges) - 1,
                         "node": full["node"], "bin": full["bin"], "err": err,
                         "basal_bin_over_node": (full["bin"]["basal_cap"]
                                                 / full["node"]["basal_cap"]),
                         "basal_bin_over_node_err": r_err})
        res[ev] = rows
    return res


def basal_threshold_mev(material: str, wall: float, depth_water_cm: float) -> float:
    """CSDA proton energy that just reaches depth_water_cm of skin behind the wall."""
    def reach(e):
        r = sdk.csda_range(e, material) - wall
        if r <= 0:
            return 0.0
        return sdk.csda_range(sdk.energy_for_range(r, material), "water")
    lo, hi = 1.0, 200.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if reach(mid) < depth_water_cm else (lo, mid)
    return math.sqrt(lo * hi)


def shipped_basal(material: str, wall: float, ev: str):
    from lunarsim import dosimetry
    fn = getattr(dosimetry, "skin_max_factor", None)   # absent before the basal commit
    if fn is None:
        return None
    f = fn(wall, ev, material=material)
    return f["factor"] if f else None


def report(kernel: Path = DEST, events=EVENTS, out=None) -> dict:
    K = json.loads(Path(kernel).read_text())
    res = analyse(K, events)
    L = ["Basal-layer probe (paper/spe_skin_basal_probe.py, set "
         f"{K['meta'].get('probe_set', 'thin')}): node fold (production) vs",
         "bin fold (bin-averaged response over the window, node fold outside it). Ratios",
         "to the body-averaged 0-5 mm skin; cap = 0-30 deg zenith; basal = 50-100 um in",
         "the cap; +- = seed jackknife. E_thr = CSDA energy reaching 50 / 100 um of skin",
         "behind the wall. avg bin/shipped = bin-fold body-average skin over the shipped",
         "production kernel skin at this wall (sky 1; ~1 if the body average is unbiased).",
         "Wilson 2006 T4 Aug-72 CAM skin, lunar = free space / 2 (report-only).", ""]
    for ev in events:
        L.append(f"== {ev}")
        for r in res[ev]:
            m, w = r["material"], r["wall_gcm2"]
            n, b, en, eb = r["node"], r["bin"], r["err"]["node"], r["err"]["bin"]
            t50 = basal_threshold_mev(m, w, 0.005)
            t100 = basal_threshold_mev(m, w, 0.010)
            sh = shipped_basal(m, w, ev)
            shs = f"{sh:.2f}" if sh else "n/a"
            lo, hi = r["window_mev"]
            L.append(f"  {m[:4]} {w:g} g/cm2   E_thr {t50:.1f}/{t100:.1f} MeV   "
                     f"bins {lo:g}-{hi:g} MeV x{r['n_bins']}   shipped basal {shs}")
            ss = sc.shipped_skin(m, w, ev)
            sss = f"{b['avg'] / ss:.3f}" if ss else "n/a"
            L.append(f"    avg skin bin/node {b['avg'] / n['avg']:.3f}   bin/shipped {sss}   "
                     f"cap node {n['cap']:.2f}±{en['cap']:.2f}  bin {b['cap']:.2f}±{eb['cap']:.2f}")
            L.append(f"    basal node {n['basal_cap']:.2f}±{en['basal_cap']:.2f}  "
                     f"bin {b['basal_cap']:.2f}±{eb['basal_cap']:.2f}   bin/node "
                     f"{r['basal_bin_over_node']:.3f}±{r['basal_bin_over_node_err']:.3f}")
            L.append("    cap profile (bin):  " + "  ".join(
                f"{ln} {b[ln]:.2f}" for ln, *_ in FINE_LAYERS))
            L.append("    cap profile (node): " + "  ".join(
                f"{ln} {n[ln]:.2f}" for ln, *_ in FINE_LAYERS))
            wl = WILSON_LUNAR_SKIN.get((m, w)) if ev == "aug1972" else None
            if wl:
                gy = GUI_SKY * Q_SKIN
                L.append(f"    Gy-Eq @sky {GUI_SKY}: most-exposed node "
                         f"{n['avg'] * n['basal_cap'] * gy:.1f} / bin "
                         f"{b['avg'] * b['basal_cap'] * gy:.1f} / cap-bin "
                         f"{b['avg'] * b['cap'] * gy:.1f}   Wilson lunar {wl:g}")
        L.append("")
    text = "\n".join(L)
    print(text)
    if out:
        Path(out).write_text(text + "\n")
    return res


# --------------------------------------------------------------------------
# spectrum smoke test (one TOPAS run, phase space of primaries)
# --------------------------------------------------------------------------
def smoke_param_file(lo: float = SMOKE_RANGE[0], hi: float = SMOKE_RANGE[1],
                     hist: int = SMOKE_HIST) -> str:
    L = ["# spectrum smoke: uniform Continuous spectrum -> phase space (spe_skin_basal_probe)",
         "i:Ts/Seed = 1", "i:Ts/NumberOfThreads = 1", 'b:Ts/PauseBeforeQuit = "False"',
         "i:Ts/ShowHistoryCountAtInterval = 0", f's:Ph/Default/Type = "{config.PHYSICS}"',
         's:Ge/World/Type = "TsBox"', 's:Ge/World/Material = "Vacuum"',
         "d:Ge/World/HLX = 50 cm", "d:Ge/World/HLY = 50 cm", "d:Ge/World/HLZ = 50 cm",
         's:Ge/Probe/Type = "TsSphere"', 's:Ge/Probe/Parent = "World"',
         's:Ge/Probe/Material = "Vacuum"', "d:Ge/Probe/RMax = 5 cm",
         's:So/Smoke/Type = "Beam"', 's:So/Smoke/Component = "World"',
         's:So/Smoke/BeamParticle = "proton"']
    L += spectrum_lines("Smoke", lo, hi)
    L += ['s:So/Smoke/BeamPositionDistribution = "None"',
          's:So/Smoke/BeamAngularDistribution = "None"',
          f"i:So/Smoke/NumberOfHistoriesInRun = {hist}",
          's:Sc/PS/Quantity = "PhaseSpace"', 's:Sc/PS/Surface = "Probe/AnySurface"',
          's:Sc/PS/OutputType = "ASCII"', 's:Sc/PS/OutputFile = "ps_smoke"',
          's:Sc/PS/IfOutputFileAlreadyExists = "Overwrite"']
    return "\n".join(L) + "\n"


def spectrum_check(energies: list, lo: float = SMOKE_RANGE[0],
                   hi: float = SMOKE_RANGE[1], nb: int = 6) -> dict:
    """Uniformity test: 6-bin chi^2 (5 dof; fail above 20.5, p~0.001), range and a
    distinct-value count (a discrete reading would give only SPEC_POINTS values)."""
    n = len(energies)
    tol = 2 * SPEC_EPS
    below = [e for e in energies if e < lo - tol]
    above = [e for e in energies if e > hi + tol]
    ok_range = n > 0 and not below and not above
    cnt = [0] * nb
    for e in energies:
        if lo - tol <= e <= hi + tol:
            cnt[min(nb - 1, max(0, int((e - lo) / (hi - lo) * nb)))] += 1
    n_in = sum(cnt)
    exp = n_in / nb if n_in else 1.0
    chi2 = sum((c - exp) ** 2 / exp for c in cnt)
    distinct = len({round(e, 4) for e in energies})
    ok = bool(n >= 1000 and ok_range and chi2 < 20.5 and distinct > 10 * SPEC_POINTS)
    return {"n": n, "counts": cnt, "chi2": chi2, "distinct": distinct,
            "in_range": ok_range, "n_below": len(below), "n_above": len(above),
            "mean_below": statistics.fmean(below) if below else None,
            "min": min(energies) if n else None, "max": max(energies) if n else None,
            "pass": ok}


def read_smoke(run_dir: Path) -> list:
    """Primary energies (MeV) from the smoke ASCII phase space. The energy column is
    taken from the .header TOPAS writes next to it ("6: Energy [MeV]"), else 6th."""
    f = Path(run_dir) / "ps_smoke.phsp"
    if not f.exists():
        raise SystemExit(f"{f} missing: did the smoke run finish?")
    ie = 5
    hdr = f.with_suffix(".header")
    if hdr.exists():
        for line in hdr.read_text().splitlines():
            num, _, label = line.strip().partition(":")
            if num.isdigit() and label.strip().startswith("Energy"):
                ie = int(num) - 1
                break
    out = []
    for line in f.read_text().splitlines():
        c = line.split()
        if len(c) < max(8, ie + 1):
            continue
        try:
            out.append(float(c[ie]))
        except ValueError:
            continue
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("spectrum-smoke")
    ps.add_argument("--out", type=Path, required=True)
    pk = sub.add_parser("spectrum-check")
    pk.add_argument("--out", type=Path, required=True)
    pe = sub.add_parser("emit")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--seeds", type=int, default=sdk.SEEDS)
    pe.add_argument("--threads", type=int, default=1)
    pe.add_argument("--set", dest="probe_set", choices=sorted(SETS), default="thin")
    pc = sub.add_parser("collect")
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--dest", type=Path, default=DEST)
    pr = sub.add_parser("report")
    pr.add_argument("--kernel", type=Path, default=DEST)
    pr.add_argument("--write", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "spectrum-smoke":
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "run.txt").write_text(smoke_param_file())
        print(f"smoke run -> {a.out / 'run.txt'}")
    elif a.cmd == "spectrum-check":
        r = spectrum_check(read_smoke(a.out))
        print(f"spectrum smoke: n={r['n']} counts={r['counts']} chi2={r['chi2']:.1f} "
              f"distinct={r['distinct']} range={r['min']:.4g}-{r['max']:.4g} MeV "
              f"below={r['n_below']} (mean {r['mean_below'] or 0:.3g}) "
              f"above={r['n_above']} -> "
              f"{'PASS' if r['pass'] else 'FAIL'}")
        return 0 if r["pass"] else 1
    elif a.cmd == "emit":
        emit(a.out, seeds=a.seeds, threads=a.threads, probe_set=a.probe_set)
    elif a.cmd == "collect":
        collect(a.out, a.dest)
    else:
        report(a.kernel, out=a.write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
