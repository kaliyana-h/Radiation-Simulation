#!/usr/bin/env python3
"""Add a measured ~20 g/cm2 anchor to the per-element thin-wall GCR kernel.

Why. The shipped per-element Al kernel has anchors at 0 / 2.025 / 10 / 50 g/cm2
only, and the fold interpolates log-log between them. The kernel->flood gate sits
at 19 g/cm2, inside the 10 -> 50 interval. paper/qbar_breakdown.py (2026-12-07)
showed that the interpolation itself is ambiguous there:

  production (interpolate the shell SUM)   E@19 = 184.4 mSv/yr
  per-species (interpolate each species)   E@19 = 172.0 mSv/yr   (-6.7%)

A sum of power laws is convex in log-log, so the two disagree. The PC flood at 19
leaned toward production by ~1.2 sigma, which does not settle it. A measured
anchor at ~20 removes the ambiguity: 19 is then 0.93 of the way to an anchor, not
interpolated across a 5x span.

What runs. One new anchor (default 20, --depth 19 makes the gate exact), on the
same setup as the shipped 50 anchor:

  aluminium shell wall, production skin (skin_mode phantom),
  45 cm beam spot, 17 histories per beam (shell R_out ~22.4 cm at 20 g/cm2 sits
  just above the 22 cm production spot, so the 22 cm spot would under-light it),
  base nodes  (62) composition "perelement"       -> runs in <out>/base
  tail nodes  (20) composition "perelement_tail"  -> runs in <out>/tail

Base and tail go in separate directories because generate._run_name keys runs by
(species, node index, seed), and the node indices of the two node sets overlap.

R is normalised by the variant's own phi_ff (45 cm, 17 histories), as for the 50
anchor, so the new point is on the same scale as the shipped ones. Species
metadata (z, a, abundance, particle, group) is copied from the shipped 50 point,
so the fold sees exactly the same spectrum model; only the new point is added.

TARGET-BLIND: no external dose enters. The acceptance reads are the tool against
itself (candidate vs shipped fold, closure of the two interpolations) and the
same-physics flood at 19 (qbar_breakdown al19.json, already run).

The output is a CANDIDATE file, not shipped. test_crossover_coherence pins the
shipped numbers and headline_context.GATE_STEP is measured on the shipped kernel;
promotion (and any GATE_STEP update) is the user's decision.

Usage (PC):
  .venv/bin/python paper/kernel_anchor20.py emit --out runs/anchor20
  export TOPAS_G4_DATA_DIR=~/G4Data
  bash runs/anchor20/run_all.sh 2>&1 | tee runs/anchor20.log
  .venv/bin/python paper/kernel_anchor20.py merge --runs runs/anchor20
  .venv/bin/python paper/kernel_anchor20.py compare --flood-dir runs/qbar/v1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lunarsim.kernel_gen import config, generate, templates  # noqa: E402

MATERIAL = "aluminium"
DEPTH = 20.0
SPOT_CM = 45.0
HISTORIES = 17           # same per-run fluence as production (cf. kernel_spot45_regen)
SKIN_MODE = "phantom"
BASE_COMPOSITION = "perelement"
TAIL_COMPOSITION = "perelement_tail"
BASE_SEEDS = 16
TAIL_SEEDS = 8
PARTS = {"base": BASE_COMPOSITION, "tail": TAIL_COMPOSITION}
DATA = REPO_ROOT / "lunarsim" / "data"
SHIPPED = DATA / "gcr_thinwall_kernel_perelem.json"
DEST = DATA / "gcr_thinwall_kernel_perelem_anchor20.json"
KNOBS = {"beam_spot_cm": SPOT_CM, "histories": HISTORIES, "skin_mode": SKIN_MODE}
COMPARE_DEPTHS = (10.0, 15.0, 19.0, 20.0, 25.0, 30.0, 40.0, 50.0)
SECONDS_PER_YEAR = 365.25 * 86400.0


def phi_ff() -> float:
    return templates.phi_ff(SPOT_CM, HISTORIES)


def shell_r_out_cm(depth: float) -> float:
    """Outer radius of the Al shell at `depth` g/cm2 (wall starts at the phantom)."""
    return config.WALL_RMIN_CM + depth / config.MATERIALS[MATERIAL]["density"]


# --------------------------------------------------------------------------
# EMIT
# --------------------------------------------------------------------------
def _emit_part(out: Path, composition: str, depth: float, seeds: int,
               threads: int) -> int:
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    man = {"material": MATERIAL, "composition": composition, "wall_geometry": "shell",
           **KNOBS, "phi_ff_cm2": phi_ff(), "seeds": seeds, "threads": threads,
           "grid_gcm2": [depth], "runs": []}
    for sname, s in config.species_for(composition).items():
        for j in range(len(s["nodes_pernuc_mev"])):
            for seed in range(1, seeds + 1):
                rn = generate._run_name(MATERIAL, depth, sname, j, seed)
                (runs / rn).mkdir(exist_ok=True)
                (runs / rn / "run.txt").write_text(templates.build_param_file(
                    MATERIAL, depth, sname, j, seed, threads, composition,
                    "shell", **KNOBS))
                man["runs"].append({"name": rn, "wall_gcm2": depth, "species": sname,
                                    "node": j, "seed": seed})
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    generate._write_runner(out)
    return len(man["runs"])


def emit(out: Path, depth: float = DEPTH, base_seeds: int = BASE_SEEDS,
         tail_seeds: int = TAIL_SEEDS, threads: int = 1) -> dict:
    r_out = shell_r_out_cm(depth)
    if r_out >= SPOT_CM:
        raise SystemExit(f"shell R_out {r_out:.1f} cm >= {SPOT_CM:g} cm spot")
    n = {"base": _emit_part(out / "base", BASE_COMPOSITION, depth, base_seeds, threads),
         "tail": _emit_part(out / "tail", TAIL_COMPOSITION, depth, tail_seeds, threads)}
    top = out / "run_all.sh"
    top.write_text(
        "#!/usr/bin/env bash\n"
        "# Both halves of the anchor batch: base nodes, then tail nodes.\n"
        "set -uo pipefail\n"
        'here="$(cd "$(dirname "$0")" && pwd)"\n'
        'bash "$here/base/run_all.sh"\n'
        'bash "$here/tail/run_all.sh"\n')
    top.chmod(0o755)
    print(f"{depth:g} g/cm2 anchor, shell R_out {r_out:.1f} cm, {SPOT_CM:g} cm spot, "
          f"{HISTORIES} histories:")
    print(f"  base {n['base']} runs ({base_seeds} seeds), "
          f"tail {n['tail']} runs ({tail_seeds} seeds) -> {out}")
    return n


# --------------------------------------------------------------------------
# MERGE
# --------------------------------------------------------------------------
def _check_manifest(d: Path, composition: str) -> dict:
    m = json.loads((d / "manifest.json").read_text())
    want = {"material": MATERIAL, "composition": composition, "wall_geometry": "shell",
            **KNOBS}
    bad = {k: (m.get(k), v) for k, v in want.items() if m.get(k) != v}
    if bad:
        raise SystemExit(f"{d}: manifest does not match the anchor setup "
                         f"(got, want): {bad}")
    if len(m["grid_gcm2"]) != 1:
        raise SystemExit(f"{d}: expected one anchor, got {m['grid_gcm2']}")
    return m


def _count_missing(d: Path, composition: str, depth: float, seeds: int) -> list:
    f0, _ = templates.scorer_csv_names(config.organs_from_reference()[0][0])
    miss = []
    for sname, s in config.species_for(composition).items():
        for j in range(len(s["nodes_pernuc_mev"])):
            for seed in range(1, seeds + 1):
                rn = generate._run_name(MATERIAL, depth, sname, j, seed)
                if not (d / "runs" / rn / f"{f0}.csv").exists():
                    miss.append(rn)
    return miss


def build_point(runs: Path) -> dict:
    """Collect base + tail at the anchor, 45 cm normalisation."""
    got, depths = {}, set()
    for part, comp in PARTS.items():
        d = runs / part
        m = _check_manifest(d, comp)
        depth = float(m["grid_gcm2"][0])
        depths.add(depth)
        miss = _count_missing(d, comp, depth, m["seeds"])
        if miss:
            raise SystemExit(f"{d}: {len(miss)} runs have no output, e.g. {miss[:3]}")
        got[part] = generate._collect_point(d / "runs", MATERIAL, depth, m["seeds"],
                                            comp, phi_ff())
        got["seeds_" + part] = m["seeds"]
    if len(depths) != 1:
        raise SystemExit(f"base and tail anchors differ: {sorted(depths)}")
    got["depth"] = depths.pop()
    return got


def insert_anchor(K: dict, built: dict) -> dict:
    """Return a copy of K with the new anchor added. The point is a deep copy of
    the shipped 50 point (same species metadata, node lists) with R/Rsem replaced;
    no existing point is touched."""
    K = copy.deepcopy(K)
    depth = float(built["depth"])
    if any(float(p["wall_gcm2"]) == depth for p in K["points"]):
        raise SystemExit(f"kernel already has a {depth:g} g/cm2 anchor")
    organs = [o for o, _ in config.organs_from_reference()]
    (p50,) = [p for p in K["points"] if p["wall_gcm2"] == 50.0]
    new = copy.deepcopy(p50)
    pb, pt = built["base"]["species"], built["tail"]["species"]
    if set(pb) != set(new["species"]) or set(pt) != set(new["species"]):
        raise SystemExit(f"species mismatch: shipped {sorted(new['species'])}, "
                         f"base {sorted(pb)}, tail {sorted(pt)}")
    for sname, sp in new["species"].items():
        nodes = pb[sname]["nodes_pernuc_mev"] + pt[sname]["nodes_pernuc_mev"]
        if [float(x) for x in nodes] != [float(x) for x in sp["nodes_pernuc_mev"]]:
            raise SystemExit(f"{sname}: anchor nodes {nodes} != shipped "
                             f"{sp['nodes_pernuc_mev']}")
        for o in organs:
            for q in ("D", "I"):
                sp["R"][o][q] = pb[sname]["R"][o][q] + pt[sname]["R"][o][q]
                sp["Rsem"][o][q] = pb[sname]["Rsem"][o][q] + pt[sname]["Rsem"][o][q]
    new["wall_gcm2"] = depth
    new["seeds"] = built["seeds_base"]
    new["sem_estimator"] = "sample"
    # keep the file's existing order and append (the fold sorts by wall_gcm2)
    K["points"].append(new)
    K["meta"]["areal_grid_gcm2"] = [p["wall_gcm2"] for p in K["points"]]
    K["meta"][f"anchor{depth:g}_spot45"] = {
        "wall_gcm2": depth, "beam_spot_cm": SPOT_CM, "histories": HISTORIES,
        "phi_ff_cm2": phi_ff(), "shell_r_out_cm": shell_r_out_cm(depth),
        "seeds_base_nodes": built["seeds_base"], "seeds_tail_nodes": built["seeds_tail"],
        "provenance": generate._provenance(),
        "note": (f"Added {depth:g} g/cm2 anchor (paper/kernel_anchor20.py) to remove the "
                 "10->50 log-log interpolation ambiguity at the 19 g/cm2 gate "
                 "(shell-sum vs per-species E@19 184.4 vs 172.0, qbar_breakdown "
                 "2026-12-07). 45 cm spot, 17 histories, production skin, same setup "
                 "as the anchor50_spot45 rebuild. Other anchors unchanged."),
    }
    return K


def merge(runs: Path, base: Path = SHIPPED, dest: Path = DEST) -> dict:
    built = build_point(runs)
    K = insert_anchor(json.loads(base.read_text()), built)
    dest.write_text(json.dumps(K, indent=2))
    print(f"added the {built['depth']:g} g/cm2 anchor to {base.name} -> {dest}")
    return K


# --------------------------------------------------------------------------
# COMPARE (laptop or PC; no MC)
# --------------------------------------------------------------------------
def _eff_from_bands(bands: dict) -> tuple[float, float]:
    D = sum(v["D"] for v in bands.values())
    H = sum(v["H"] for v in bands.values())
    return D, H


def fold_table(path: Path | None, depths=COMPARE_DEPTHS, phi: float = 400.0) -> dict:
    """{depth: {E, sem, D, Q, E_ps}} folding the per-element path on `path`
    (None = shipped). E_ps is the per-species interpolation of E."""
    from lunarsim import dosimetry as D
    from paper import qbar_breakdown as QB
    from paper.tail_vs_flood import perelem_kernel
    import contextlib
    ctx = perelem_kernel(path) if path is not None else contextlib.nullcontext()
    out = {}
    with ctx:
        for ad in depths:
            f = D.fold_gcr_thinwall(QB.al_dome(ad), phi)
            kb = QB.kernel_breakdown(ad, phi)
            _d, h_ps = _eff_from_bands(kb["bands"]["eff"])
            E = f["E_sv_s"] * SECONDS_PER_YEAR * 1e3
            out[ad] = {"E": E, "sem": f["sem_E_sv_s"] * SECONDS_PER_YEAR * 1e3,
                       "D": f["D_eff_gy_s"] * 86400.0 * 1e3,
                       "Q": f["E_sv_s"] / f["D_eff_gy_s"],
                       "E_ps": h_ps * SECONDS_PER_YEAR * 1e3, "t": kb["t"]}
    return out


def compare(cand: Path = DEST, depths=COMPARE_DEPTHS, phi: float = 400.0,
            flood_dir: Path | None = None) -> dict:
    from lunarsim import headline_context as HC
    ship = fold_table(None, depths, phi)
    new = fold_table(cand, depths, phi)
    print(f"per-element kernel fold, Al dome, phi {phi:g} MV  (E mSv/yr, D mGy/day)")
    print(f"{'g/cm2':>6} | {'ship E':>7} {'ship Eps':>8} {'ps/sum':>6} | "
          f"{'cand E':>7} {'±':>5} {'cand Eps':>8} {'ps/sum':>6} | "
          f"{'cand/ship':>9} {'D c/s':>6} {'Q ship':>6} {'Q cand':>6}")
    for ad in depths:
        s, c = ship[ad], new[ad]
        print(f"{ad:6g} | {s['E']:7.1f} {s['E_ps']:8.1f} {s['E_ps']/s['E']:6.3f} | "
              f"{c['E']:7.1f} {c['sem']:5.1f} {c['E_ps']:8.1f} {c['E_ps']/c['E']:6.3f} | "
              f"{c['E']/s['E']:9.3f} {c['D']/s['D']:6.3f} {s['Q']:6.3f} {c['Q']:6.3f}")
    g = float(getattr(HC, "GATE_STEP", float("nan")))
    if 19.0 in ship:
        r = ship[19.0]["E"] / new[19.0]["E"]
        print(f"\nE@19: shipped {ship[19.0]['E']:.1f} (per-species {ship[19.0]['E_ps']:.1f})"
              f" -> candidate {new[19.0]['E']:.1f}")
        print(f"GATE_STEP {g:.3f} (measured on shipped) -> {g * r:.3f} if the candidate "
              "is promoted (same flood numerator)")
        print(f"Read: candidate E@19 near {ship[19.0]['E']:.1f} => the production shell-sum "
              f"chord was right; near {ship[19.0]['E_ps']:.1f} => per-species was right. "
              "ps/sum -> 1.000 at the new anchor is the closure check.")
    if flood_dir is not None:
        from paper import qbar_breakdown as QB
        from paper.tail_vs_flood import perelem_kernel
        p = Path(flood_dir)
        if p.suffix != ".json":          # accept the run dir or the al19.json itself
            p = p / "al19.json"
        if not p.exists():
            print(f"\n(no {p}; skip the flood breakdown)")
        else:
            fl = json.loads(p.read_text())["flood"]
            print(f"\n--- qbar_breakdown at 19 vs {p} on the CANDIDATE kernel ---")
            with perelem_kernel(cand):
                QB.print_compare(QB.kernel_breakdown(19.0, phi), fl)
    return {"shipped": ship, "candidate": new}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("emit")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--depth", type=float, default=DEPTH)
    pe.add_argument("--base-seeds", type=int, default=BASE_SEEDS)
    pe.add_argument("--tail-seeds", type=int, default=TAIL_SEEDS)
    pe.add_argument("--threads", type=int, default=1)
    pm = sub.add_parser("merge")
    pm.add_argument("--runs", type=Path, required=True)
    pm.add_argument("--base", type=Path, default=SHIPPED)
    pm.add_argument("--dest", type=Path, default=DEST)
    pc = sub.add_parser("compare")
    pc.add_argument("--cand", type=Path, default=DEST)
    pc.add_argument("--depths", type=float, nargs="+", default=list(COMPARE_DEPTHS))
    pc.add_argument("--phi", type=float, default=400.0)
    pc.add_argument("--flood-dir", type=Path, default=None,
                    help="qbar_breakdown run dir holding al19.json (or the file itself)")
    a = ap.parse_args(argv)
    if a.cmd == "emit":
        emit(a.out, a.depth, a.base_seeds, a.tail_seeds, a.threads)
    elif a.cmd == "merge":
        merge(a.runs, a.base, a.dest)
    else:
        compare(a.cand, a.depths, a.phi, a.flood_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
