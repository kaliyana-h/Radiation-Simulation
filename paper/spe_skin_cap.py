#!/usr/bin/env python3
"""Sky-facing skin tally for the SPE kernel: cap / body-averaged skin dose ratio.

Why. The production SPE skin dose is the mean over the whole 0-0.5 cm skin shell of
the 15 cm water sphere: a BODY-AVERAGED skin (close to JAXA's definition). NASA and
RSA report a POINT skin dose on the most exposed surface, which Shavers et al. 2024
put at x2.7 the body average at 5 g/cm2 and x2.0 at 20 g/cm2 for Oct-1989
(the check values below). This harness MEASURES the ratio in our own geometry rather
than borrowing the factor; its basal ratios are shipped as dosimetry.SKIN_MAX_FACTOR
(the GUI's most-exposed skin).

What it does. Same run as paper/spe_depth_kernel.py (r15 phantom, wall shell, base
31-node proton grid, 8 seeds, D/I/N scorers, upper-hemisphere ring sources), except
that the single skin shell is replaced by a grid of sub-volumes that tile it:
  * zenith bands (TsSphere STheta/DTheta, theta from +Z = the sky side, where the
    kernel's ring sources sit): 0-30 (the sky-facing CAP), 30-60, 60-90, 90-180 deg;
  * radial layers: 0-50 um, 50-100 um (the BASAL layer) and 0.1-5 mm depth.
TOPAS volumes cannot overlap, so the sub-volumes REPLACE the skin shell. The skin
shell's mean is recovered as the mass-weighted mean of the sub-volumes and checked
against the shipped kernel (should be ~1 within MC error). The other shells keep
their geometry and scorers, so transport is unchanged.

Points: Al 0, 2, 5, 10, 20 g/cm2 and the EVA suit laminate at 0.25 g/cm2.
Cost: 6 points x 31 nodes x 8 seeds = 1488 runs, the size of the shipped base batch
for these depths (thin walls are the cheap end).

Output per event (feb1956/oct1989/aug1972, K2021 spectra, production log-log fold):
cap/avg (0-5 mm, 0-30 deg), basal-cap/avg (50-100 um, 0-30 deg), the zenith profile
and the leave-one-seed-out (jackknife) error of each ratio (seeds are paired, so
the shared-run noise cancels). The Shavers factors are printed beside, report-only.

TARGET-BLIND: nothing is fitted; the result is a diagnostic. Whether it replaces the
note or feeds a sky-facing skin headline is the user's call.

Usage (PC, from ~/topas):  bash paper/run_spe_skincap.sh
  or: .venv/bin/python paper/spe_skin_cap.py emit --out runs/spe_skincap
      bash runs/spe_skincap/run_all.sh
      .venv/bin/python paper/spe_skin_cap.py collect --out runs/spe_skincap
      .venv/bin/python paper/spe_skin_cap.py report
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

_spec = importlib.util.spec_from_file_location("spe_depth_kernel_skincap",
                                               HERE / "spe_depth_kernel.py")
sdk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sdk)

POINTS = [("aluminium", 0.0), ("aluminium", 2.0), ("aluminium", 5.0),
          ("aluminium", 10.0), ("aluminium", 20.0), ("evasuit", 0.25)]
ZENITH_BANDS = [(0.0, 30.0), (30.0, 60.0), (60.0, 90.0), (90.0, 180.0)]
CAP_BAND = 0
# (name, depth_in_cm, depth_out_cm); must tile the production skin shell 0-0.5 cm
LAYERS = [("epi", 0.0, 0.005), ("basal", 0.005, 0.010), ("derm", 0.010, 0.5)]
EVENTS = ("feb1956", "oct1989", "aug1972")
# Shavers et al. 2024: NASA/RSA point skin / body-averaged skin, Oct-1989
# Report-only cross-check (target-blind: never fed into SKIN_MAX_FACTOR).
SHAVERS_POINT = {5.0: 2.7, 20.0: 2.0}
DEST = HERE / "spe_skin_cap.json"
REPORT = HERE / "spe_skin_cap_report.txt"


def skin_shell() -> tuple:
    (_n, r_in, r_out), = [s for s in config.SHELLS if s[0] == "skin"]
    return r_in, r_out


def subvolumes(layers=None) -> list:
    """[(name, r_in, r_out, th_lo, th_hi)] tiling the skin shell (LAYERS by default;
    paper/spe_skin_basal_probe.py passes a finer radial split)."""
    layers = LAYERS if layers is None else layers
    r_in, r_out = skin_shell()
    R = config.PHANTOM_R_CM
    assert abs(r_out - R) < 1e-9 and abs(layers[-1][2] - (r_out - r_in)) < 1e-9
    assert abs(layers[0][1]) < 1e-12
    for (_, _, b), (_, a, _) in zip(layers, layers[1:]):
        assert abs(a - b) < 1e-12, "layers must tile the skin shell"
    out = []
    for ln, d_in, d_out in layers:
        for k, (a, b) in enumerate(ZENITH_BANDS):
            out.append((f"skin_{ln}_z{k}", R - d_out, R - d_in, a, b))
    return out


def mass(r_in: float, r_out: float, a: float, b: float) -> float:
    """Volume (= mass, uniform water) of a spherical shell segment, cm^3."""
    return (2.0 * math.pi / 3.0 * (r_out ** 3 - r_in ** 3)
            * (math.cos(math.radians(a)) - math.cos(math.radians(b))))


def run_name(material: str, wall: float, node: int, seed: int) -> str:
    return f"skincap_{material}_w{wall:g}_n{node}_s{seed}"


def build_param_file(material: str, wall: float, energy_mev: float, seed: int,
                     threads: int = 1, layers=None) -> str:
    """spe_depth_kernel's run with the skin shell replaced by the sub-volume grid."""
    sdk.set_material(material)
    sdk.set_phantom("r15")
    keep = sdk.SHELLS
    try:
        sdk.SHELLS = [s for s in keep if s[0] != "skin"]
        text = sdk.build_param_file(wall, energy_mev, seed, threads)
    finally:
        sdk.SHELLS = keep
        sdk.set_material("aluminium")
    L = ["", "# --- skin shell replaced by sky-facing sub-volumes (paper/spe_skin_cap.py)"]
    for name, r_in, r_out, a, b in subvolumes(layers):
        comp = "Shell_" + name
        L += [f's:Ge/{comp}/Type     = "TsSphere"',
              f's:Ge/{comp}/Parent   = "World"',
              f's:Ge/{comp}/Material = "G4_WATER"',
              f"d:Ge/{comp}/RMin     = {r_in:.4f} cm",
              f"d:Ge/{comp}/RMax     = {r_out:.4f} cm",
              f"d:Ge/{comp}/STheta   = {a:.4f} deg",
              f"d:Ge/{comp}/DTheta   = {b - a:.4f} deg"]
        for q in sdk.QUANTS:
            sc = f"{comp}_{q}"
            L += [f's:Sc/{sc}/Quantity   = "{sdk.SCORERS[q]}"',
                  f's:Sc/{sc}/Component  = "{comp}"',
                  f's:Sc/{sc}/OutputFile = "{sdk.csv_name(name, q)}"',
                  f's:Sc/{sc}/OutputType = "csv"',
                  f's:Sc/{sc}/IfOutputFileAlreadyExists = "Overwrite"']
        L.append("")
    return text + "\n".join(L) + "\n"


def _phi(material: str, wall: float) -> float:
    return sdk.phi_ff(wall, material=material)


def emit(out: Path, points=None, nodes=None, seeds: int = sdk.SEEDS,
         threads: int = 1) -> int:
    points = POINTS if points is None else points
    nodes = sdk.NODES_MEV if nodes is None else nodes
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    man = {"harness": "spe_skin_cap", "points": [[m, float(w)] for m, w in points],
           "nodes_mev": [float(e) for e in nodes], "seeds": seeds,
           "zenith_bands": ZENITH_BANDS, "layers": LAYERS, "runs": []}
    for m, w in points:
        for j, e in enumerate(nodes):
            for s in range(1, seeds + 1):
                rn = run_name(m, w, j, s)
                (runs / rn).mkdir(exist_ok=True)
                (runs / rn / "run.txt").write_text(build_param_file(m, w, e, s, threads))
                man["runs"].append({"name": rn, "material": m, "wall_gcm2": float(w),
                                    "node": j, "seed": s})
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    generate._write_runner(out)
    print(f"{len(man['runs'])} runs ({len(points)} points x {len(nodes)} nodes x "
          f"{seeds} seeds) -> {out}")
    return len(man["runs"])


def volumes(layers=None) -> list:
    """Every scored volume name: the sub-volumes plus the untouched shells."""
    return [v[0] for v in subvolumes(layers)] + [s[0] for s in config.SHELLS if s[0] != "skin"]


def collect(out: Path, dest: Path = DEST) -> dict:
    man = json.loads((out / "manifest.json").read_text())
    if man.get("harness") != "spe_skin_cap":
        raise SystemExit(f"{out}: not a spe_skin_cap batch")
    nodes, seeds = man["nodes_mev"], man["seeds"]
    vols = volumes()
    pts = []
    for m, w in man["points"]:
        phi = _phi(m, w)
        Rs = {v: {q: [[0.0] * len(nodes) for _ in range(seeds)] for q in sdk.QUANTS}
              for v in vols}
        for j in range(len(nodes)):
            for s in range(1, seeds + 1):
                d = out / "runs" / run_name(m, w, j, s)
                for v in vols:
                    for q in sdk.QUANTS:
                        f = d / f"{sdk.csv_name(v, q)}.csv"
                        val = generate._read_scalar_csv(f) if f.exists() else None
                        if val is None:
                            raise SystemExit(f"missing/unreadable scorer output {f}")
                        Rs[v][q][s - 1][j] = val / phi
        pts.append({"material": m, "wall_gcm2": w, "phi_ff_cm2": phi, "R_seed": Rs})
    K = {"meta": {"harness": "paper/spe_skin_cap.py", "nodes_mev": nodes, "seeds": seeds,
                  "subvolumes": subvolumes(), "units": "Gy cm^2 per free-field fluence",
                  "provenance": generate._provenance()},
         "points": pts}
    dest.write_text(json.dumps(K))
    print(f"collected {len(pts)} points -> {dest}")
    return K


def _fold_seeds(R_seed: dict, weights: list, seeds_used: list) -> dict:
    """{volume: {q: dose}} folded on the mean over seeds_used (sky 1)."""
    point = {"R": {}}
    for v, Rq in R_seed.items():
        point["R"][v] = {q: [statistics.fmean(Rq[q][s][j] for s in seeds_used)
                             for j in range(len(Rq[q][0]))] for q in Rq}
    return sdk.fold_loglog(point, weights, sky=1.0)


def ratios(dose: dict, q: str = "D") -> dict:
    """Cap/avg ratios and the zenith profile from one folded dose set."""
    sv = subvolumes()
    m = {n: mass(a, b, t0, t1) for n, a, b, t0, t1 in sv}
    avg = sum(m[n] * dose[n][q] for n in m) / sum(m.values())

    def group(sel):
        ns = [n for n, *_ in sv if sel(n)]
        return sum(m[n] * dose[n][q] for n in ns) / sum(m[n] for n in ns)

    out = {"avg": avg,
           "cap": group(lambda n: n.endswith(f"_z{CAP_BAND}")) / avg,
           "basal_cap": group(lambda n: n == f"skin_basal_z{CAP_BAND}") / avg,
           "epi_cap": group(lambda n: n == f"skin_epi_z{CAP_BAND}") / avg}
    for k in range(len(ZENITH_BANDS)):
        out[f"z{k}"] = group(lambda n, k=k: n.endswith(f"_z{k}")) / avg
    return out


def analyse(K: dict, events=EVENTS) -> dict:
    nodes, seeds = K["meta"]["nodes_mev"], K["meta"]["seeds"]
    res = {}
    for ev in events:
        wts = sdk.loglog_weights(ev, nodes)
        rows = []
        for p in K["points"]:
            allr = list(range(seeds))
            full = {q: ratios(_fold_seeds(p["R_seed"], wts, allr), q) for q in ("D", "N")}
            jk = {q: [ratios(_fold_seeds(p["R_seed"], wts, [s for s in allr if s != k]), q)
                      for k in allr] for q in ("D", "N")}
            err = {}
            for q in ("D", "N"):
                err[q] = {}
                for key in full[q]:
                    xs = [r[key] for r in jk[q]]
                    mu = statistics.fmean(xs)
                    err[q][key] = (math.sqrt((seeds - 1) / seeds * sum((x - mu) ** 2
                                                                      for x in xs))
                                   if seeds > 1 else 0.0)
            rows.append({"material": p["material"], "wall_gcm2": p["wall_gcm2"],
                         "D": full["D"], "N": full["N"], "err": err})
        res[ev] = rows
    return res


def shipped_skin(material: str, wall: float, ev: str):
    """Shipped kernel skin D at this wall (sky 1), or None if not available."""
    path = (sdk.DATA / "spe_proton_kernel_depth.json" if material == "aluminium"
            else sdk.MATERIAL_SETUP[material]["shipped"])
    if not Path(path).exists():
        return None
    K = json.loads(Path(path).read_text())
    try:
        return sdk._fold_E(K, ev, wall)["skin"]["D"][0]
    except (ValueError, KeyError):
        return None


def report(kernel: Path = DEST, events=EVENTS, out=None) -> dict:
    K = json.loads(Path(kernel).read_text())
    res = analyse(K, events)
    lines = ["Sky-facing skin tally (paper/spe_skin_cap.py): ratio to the body-averaged",
             "0-5 mm skin shell; K2021, production log-log fold; +- = seed jackknife.",
             "cap = 0-30 deg zenith, 0-5 mm; basal = 50-100 um, 0-30 deg.",
             "Shavers 2024 NASA/RSA point skin / body average (Oct-89): x2.7 @5, x2.0 @20.",
             ""]
    for ev in events:
        lines.append(f"== {ev}")
        lines.append("  wall              avg/shipped   cap(D)        basal(D)      "
                     "cap(N)        z0/z1/z2/z3 (D)        Shavers")
        for r in res[ev]:
            d, e = r["D"], r["err"]["D"]
            sh = shipped_skin(r["material"], r["wall_gcm2"], ev)
            chk = f"{d['avg'] / sh:6.3f}" if sh else "   n/a"
            sv = (f"x{SHAVERS_POINT[r['wall_gcm2']]:.1f}"
                  if r["material"] == "aluminium" and r["wall_gcm2"] in SHAVERS_POINT else "")
            lines.append(
                f"  {r['material'][:4]:4s} {r['wall_gcm2']:6g} g/cm2  {chk:>10s}   "
                f"{d['cap']:5.2f}±{e['cap']:.2f}    {d['basal_cap']:5.2f}±{e['basal_cap']:.2f}"
                f"    {r['N']['cap']:5.2f}±{r['err']['N']['cap']:.2f}    "
                f"{d['z0']:.2f}/{d['z1']:.2f}/{d['z2']:.2f}/{d['z3']:.2f}     {sv}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).write_text(text + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("emit")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--seeds", type=int, default=sdk.SEEDS)
    pe.add_argument("--threads", type=int, default=1)
    pc = sub.add_parser("collect")
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--dest", type=Path, default=DEST)
    pr = sub.add_parser("report")
    pr.add_argument("--kernel", type=Path, default=DEST)
    pr.add_argument("--write", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "emit":
        emit(a.out, seeds=a.seeds, threads=a.threads)
    elif a.cmd == "collect":
        collect(a.out, a.dest)
    else:
        report(a.kernel, out=a.write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
