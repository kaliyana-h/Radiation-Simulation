#!/usr/bin/env python3
"""Per-element (10-ion) thin-wall GCR kernels for polyethylene and the EVA laminate.

Why. Since 2026-10-28 the default fold uses the 10-ion per-element kernel, which
exists only for aluminium (gcr_thinwall_kernel_perelem.json). Every polyethylene or
suit wall therefore folds on aluminium transport and the GUI shows it amber
("indicative"). The legacy 5-ion poly/EVA kernels are not used under the per-element
default (and carry the lumped thin-wall <Q> over-read). This harness builds the
same per-element recipe through the real wall material:

  * the same 10 ions, base nodes and 20 GeV/n tail nodes as the shipped Al kernel
    (compositions perelement + perelement_tail);
  * shell wall geometry, production skin (phantom), the same organs;
  * each anchor lit by a beam spot wide enough to cover the shell's outer radius,
    with histories scaled by (spot/22)^2 so the per-run fluence on the phantom stays
    at production (R = D / phi_ff(spot, histories), same scale as every Al anchor).

Spot coverage. The shell's outer radius is 15 cm + t, t = areal / rho. The shipped
Al kernel is lit at 22 cm (R_out/spot: 0.72 @2.025, 0.85 @10) and at 45 cm for the
50 anchor (0.74). The 2026-11-05 geometry probe measured no lift at 0.85 (Al 10,
1.018) and a 1.21 skin lift when under-lit (Al 50 at 22 cm, 1.52). Polyethylene is
2.9x thicker per g/cm2, so its 10 anchor (R_out 25.6 cm) is ALSO under-lit at 22 cm,
not just the 50 anchor (68.2 cm). Spots below give R_out/spot <= 0.75 everywhere,
inside the measured-null band. `plan` prints the check; `emit` refuses > 0.87.

Bare anchor. The 0 g/cm2 point has no wall, so its TOPAS input is identical to the Al
kernel's (same physics, phantom, seeds); it is copied from the shipped Al kernel,
not re-run. `validate` checks it is identical (bare ratio = 1.000 exactly).

Outputs are CANDIDATES: lunarsim/data/gcr_thinwall_kernel_perelem_{poly,eva}_candidate.json,
which dosimetry ignores. Promotion (the user's decision, after `validate`) is a rename
to gcr_thinwall_kernel_perelem_{poly,eva}.json, which dosimetry then picks up
automatically for polyethylene / suit walls under the per-element model. TARGET-BLIND: no external dose enters; the
acceptance reads are tool-vs-itself (candidate vs the Al per-element kernel at the
same areal density). No CAL change.

Usage (PC, inside tmux; see paper/run_perelem_material.sh):
  .venv/bin/python paper/kernel_material_perelem.py plan
  .venv/bin/python paper/kernel_material_perelem.py emit --material polyethylene --out runs/perelem_poly
  bash runs/perelem_poly/run_all.sh 2>&1 | tee runs/perelem_poly.log
  .venv/bin/python paper/kernel_material_perelem.py merge --material polyethylene --out runs/perelem_poly
  .venv/bin/python paper/kernel_material_perelem.py validate --material polyethylene
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lunarsim.kernel_gen import config, generate, templates  # noqa: E402

BASE_COMPOSITION = "perelement"
TAIL_COMPOSITION = "perelement_tail"
SKIN_MODE = "phantom"
WALL_GEOMETRY = "shell"
DATA = REPO_ROOT / "lunarsim" / "data"
# The material runs here are VACUUM (no regolith floor), so they are compared with,
# and take their bare 0 g/cm2 point from, the Al kernel WITHOUT the floor lift. Since
# the 2026-12-14 floor promotion the shipped Al file is lifted; the vacuum copy is
# kept as *_prefloor.json (the shipped name is only a fallback for old checkouts).
AL_SHIPPED = DATA / "gcr_thinwall_kernel_perelem.json"
AL_PREFLOOR = DATA / "gcr_thinwall_kernel_perelem_prefloor.json"
AL_KERNEL = AL_PREFLOOR if AL_PREFLOOR.exists() else AL_SHIPPED
DEST = {"polyethylene": DATA / "gcr_thinwall_kernel_perelem_poly.json",
        "evasuit": DATA / "gcr_thinwall_kernel_perelem_eva.json",
        # Water has no kernel yet: merge writes the VACUUM candidate, the floor probe
        # (kernel_floor_probe.py --material water) lifts it, and only that lifted
        # kernel is promoted to this name.
        "water": DATA / "gcr_thinwall_kernel_perelem_water.json"}
# merge writes a CANDIDATE (not picked up by dosimetry); promotion = rename to DEST.
CAND = {m: d.with_name(d.stem + "_candidate.json") for m, d in DEST.items()}
# Legacy 5-ion material kernels: their material/Al ratios are printed next to the new
# ones as a sanity reference (not a gate; they carry the lumped <Q> over-read).
LEGACY = {"polyethylene": DATA / "gcr_thinwall_kernel_poly.json",
          "evasuit": DATA / "gcr_thinwall_kernel_eva.json"}
LEGACY_AL = DATA / "gcr_thinwall_kernel.json"

# Largest R_out/spot accepted: Al 10 at 22 cm (0.85) measured no lift (1.018).
MAX_FILL = 0.87


@dataclasses.dataclass(frozen=True)
class Anchor:
    wall_gcm2: float
    spot_cm: float
    seeds_base: int
    seeds_tail: int

    @property
    def histories(self) -> int:
        """Histories per beam that keep the production per-run phantom fluence."""
        return max(config.HISTORIES,
                   round(config.HISTORIES * (self.spot_cm / config.BEAM_SPOT_CM) ** 2))

    def phi_ff(self) -> float:
        return templates.phi_ff(self.spot_cm, self.histories)


# Seeds mirror the shipped Al kernel (4 base / 4 tail on thin anchors; 8 tail at 50).
# Poly 50 base: 16 seeds (Al used the 36 the geometry probe had already run). The 50
# anchor only sets the 10->19 g/cm2 interpolation (the flood takes over above 19),
# and at 70 histories/beam each run costs ~17x a production run; --seeds50 overrides.
ANCHORS = {
    "polyethylene": (Anchor(2.025, 22.0, 4, 4),    # R_out 17.2 cm, fill 0.78
                     Anchor(10.0, 35.0, 4, 4),     # R_out 25.6 cm, fill 0.73
                     Anchor(50.0, 92.0, 16, 8)),   # R_out 68.2 cm, fill 0.74
    "evasuit": (Anchor(0.5, 22.0, 4, 4),           # R_out 17.0 cm, fill 0.77
                Anchor(1.0, 22.0, 4, 4)),          # R_out 19.0 cm, fill 0.86
    # Water: same grid as Al (incl. the 20 anchor that pins the 10->19 interpolation).
    "water": (Anchor(2.025, 22.0, 4, 4),           # R_out 17.0 cm, fill 0.77
              Anchor(10.0, 35.0, 4, 4),            # R_out 25.0 cm, fill 0.71
              Anchor(20.0, 48.0, 4, 4),            # R_out 35.0 cm, fill 0.73
              Anchor(50.0, 88.0, 16, 8)),          # R_out 65.0 cm, fill 0.74
}
# Anchors that were added to a material AFTER its kernel shipped. They are built on
# their own (emit/merge --walls) and spliced into the existing kernel (merge --into),
# so the finished anchors are not re-run.
ANCHORS_ADDED = {
    # Poly had no 20 anchor: E@19 interpolated a lifted 10 and an unlifted 50 (as Al
    # did before its 20 anchor, which moved Al E@19 by -4.6%).
    "polyethylene": (Anchor(20.0, 50.0, 4, 4),)    # R_out 36.3 cm, fill 0.73
}


def anchors_for(material: str, seeds50: int | None = None,
                walls: tuple | None = None, all_seeds: int | None = None) -> tuple:
    """The material's anchors (plus any added ones), optionally only `walls`.

    `all_seeds` (needs `walls`) sets the base AND tail seed count of those anchors.
    Seeds are numbered 1..N, so extending a finished batch keeps its runs."""
    if all_seeds is not None and walls is None:
        raise SystemExit("--seeds needs --walls (which anchors to extend)")
    pool = ANCHORS[material] + ANCHORS_ADDED.get(material, ())
    if walls is None:
        pool = ANCHORS[material]
    else:
        want = {float(w) for w in walls}
        pool = tuple(a for a in pool if a.wall_gcm2 in want)
        missing = want - {a.wall_gcm2 for a in pool}
        if missing:
            raise SystemExit(f"{material}: no anchor at {sorted(missing)} g/cm2 "
                             f"(have {sorted(a.wall_gcm2 for a in ANCHORS[material] + ANCHORS_ADDED.get(material, ()))})")
    out = []
    for a in pool:
        if seeds50 is not None and a.wall_gcm2 == 50.0:
            a = dataclasses.replace(a, seeds_base=int(seeds50))
        if all_seeds is not None:
            a = dataclasses.replace(a, seeds_base=int(all_seeds),
                                    seeds_tail=int(all_seeds))
        out.append(a)
    return tuple(out)


def outer_radius_cm(material: str, wall_gcm2: float) -> float:
    return config.WALL_RMIN_CM + wall_gcm2 / config.MATERIALS[material]["density"]


def fill(material: str, a: Anchor) -> float:
    return outer_radius_cm(material, a.wall_gcm2) / a.spot_cm


def _subdir(a: Anchor, part: str) -> str:
    return f"w{a.wall_gcm2:g}_{part}"


def _parts(a: Anchor):
    return (("base", BASE_COMPOSITION, a.seeds_base), ("tail", TAIL_COMPOSITION, a.seeds_tail))


def _nodes(composition: str) -> int:
    return sum(len(s["nodes_pernuc_mev"]) for s in config.species_for(composition).values())


# --------------------------------------------------------------------------
# PLAN
# --------------------------------------------------------------------------
def plan(material: str, seeds50: int | None = None, walls: tuple | None = None,
         all_seeds: int | None = None) -> dict:
    """Run counts and history-weighted cost. One cost unit = one production run
    (4 histories/beam). The reference is the shipped Al 50 anchor batch at 45 cm
    (36 x 62 base + 8 x 20 tail runs at 17 histories)."""
    rows, runs, cost = [], 0, 0.0
    for a in anchors_for(material, seeds50, walls, all_seeds):
        for part, comp, seeds in _parts(a):
            n = _nodes(comp) * seeds
            c = n * a.histories / config.HISTORIES
            rows.append({"wall": a.wall_gcm2, "part": part, "seeds": seeds, "runs": n,
                         "spot": a.spot_cm, "hist": a.histories, "cost": c,
                         "fill": fill(material, a)})
            runs += n
            cost += c
    al50 = (36 * _nodes(BASE_COMPOSITION) + 8 * _nodes(TAIL_COMPOSITION)) * 17 / config.HISTORIES
    return {"material": material, "rows": rows, "runs": runs, "cost": cost,
            "al50_cost": al50}


def print_plan(material: str, seeds50: int | None = None,
               walls: tuple | None = None,
               all_seeds: int | None = None) -> dict:
    p = plan(material, seeds50, walls, all_seeds)
    print(f"== {material} (rho {config.MATERIALS[material]['density']:g} g/cm3)")
    print("   wall  part  seeds  runs  spot_cm  hist  R_out/spot  cost(prod-run units)")
    for r in p["rows"]:
        flag = "" if r["fill"] <= MAX_FILL else "  UNDER-LIT"
        print(f"  {r['wall']:5g}  {r['part']:<4}  {r['seeds']:5d}  {r['runs']:4d}  "
              f"{r['spot']:7g}  {r['hist']:4d}  {r['fill']:10.2f}  {r['cost']:9.0f}{flag}")
    print(f"   total {p['runs']} runs, {p['cost']:.0f} cost units = "
          f"{p['cost'] / p['al50_cost']:.2f}x the Al 45 cm 50-anchor batch "
          f"({p['al50_cost']:.0f} units)")
    print(f"   bare 0 g/cm2 anchor: copied from {AL_KERNEL.name} (no wall)")
    return p


# --------------------------------------------------------------------------
# EMIT
# --------------------------------------------------------------------------
def emit(material: str, out: Path, seeds50: int | None = None, threads: int = 1,
         walls: tuple | None = None,
         all_seeds: int | None = None) -> int:
    anchors = anchors_for(material, seeds50, walls, all_seeds)
    for a in anchors:
        if fill(material, a) > MAX_FILL:
            raise SystemExit(f"{material} {a.wall_gcm2:g} g/cm2: R_out "
                             f"{outer_radius_cm(material, a.wall_gcm2):.1f} cm / spot "
                             f"{a.spot_cm:g} cm = {fill(material, a):.2f} > {MAX_FILL}")
        if outer_radius_cm(material, a.wall_gcm2) + a.spot_cm >= config.BEAM_RADIUS_CM:
            raise SystemExit("beam disc would overlap the wall; raise BEAM_RADIUS_CM")
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    # Most expensive anchors first, so the long runs start while the pool is full.
    for a in sorted(anchors, key=lambda a: -a.histories):
        for part, comp, seeds in _parts(a):
            d = out / _subdir(a, part)
            runs = d / "runs"
            runs.mkdir(parents=True, exist_ok=True)
            man = {"material": material, "composition": comp,
                   "wall_geometry": WALL_GEOMETRY, "skin_mode": SKIN_MODE,
                   "beam_spot_cm": a.spot_cm, "histories": a.histories,
                   "phi_ff_cm2": a.phi_ff(), "seeds": seeds, "threads": threads,
                   "grid_gcm2": [a.wall_gcm2], "runs": []}
            for sname, s in config.species_for(comp).items():
                for j in range(len(s["nodes_pernuc_mev"])):
                    for seed in range(1, seeds + 1):
                        rn = generate._run_name(material, a.wall_gcm2, sname, j, seed)
                        (runs / rn).mkdir(exist_ok=True)
                        (runs / rn / "run.txt").write_text(templates.build_param_file(
                            material, a.wall_gcm2, sname, j, seed, threads, comp,
                            WALL_GEOMETRY, beam_spot_cm=a.spot_cm,
                            histories=a.histories, skin_mode=SKIN_MODE))
                        man["runs"].append({"name": rn, "wall_gcm2": a.wall_gcm2,
                                            "species": sname, "node": j, "seed": seed})
            (d / "manifest.json").write_text(json.dumps(man, indent=2))
            total += len(man["runs"])
            print(f"  {d.name}: {len(man['runs'])} runs (spot {a.spot_cm:g} cm, "
                  f"{a.histories} hist, {seeds} seeds)")
    order = [_subdir(a, part) for a in sorted(anchors, key=lambda a: -a.histories)
             for part, _c, _s in _parts(a)]
    _write_runner(out, order)
    print(f"emitted {total} runs for {material} -> {out}")
    print(f"  next: export TOPAS_G4_DATA_DIR=~/G4Data && bash {out}/run_all.sh")
    return total


def _write_runner(out: Path, order: list) -> None:
    """One process pool over every sub-batch (expensive first). Resumable: a run that
    already wrote its first scorer CSV is skipped, so a re-launch after a crash or
    reboot only does the missing runs."""
    f0, _ = templates.scorer_csv_names(config.organs_from_reference()[0][0])
    script = out / "run_all.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "# Per-element material kernel batch (kernel_material_perelem.py). Resumable:\n"
        f"# runs with an existing {f0}.csv are skipped. Override TOPAS / NPROC.\n"
        "set -uo pipefail\n"
        ': "${TOPAS_G4_DATA_DIR:?set TOPAS_G4_DATA_DIR to your G4Data dir}"\n'
        'export TOPAS=${TOPAS:-$HOME/topas/bin/topas}\n'
        'NPROC=${NPROC:-$(nproc)}\n'
        'cd "$(dirname "$0")"\n'
        f'ORDER=({" ".join(order)})\n'
        'LIST=$(mktemp)\n'
        'for d in "${ORDER[@]}"; do\n'
        '  for r in "$d"/runs/*/; do\n'
        f'    [ -f "${{r}}{f0}.csv" ] || echo "${{r%/}}"\n'
        '  done\n'
        'done > "$LIST"\n'
        'echo "running $(wc -l < "$LIST") TOPAS jobs, $NPROC at a time..."\n'
        "xargs -a \"$LIST\" -P \"$NPROC\" -I{} bash -c '\n"
        '  cd "{}" && "$TOPAS" run.txt > topas.log 2>&1 \\\n'
        '    && echo "ok  {}" || echo "FAIL {} (see {}/topas.log)"\n'
        "'\n"
        'rm -f "$LIST"\n'
        'echo "batch complete."\n'
    )
    script.chmod(0o755)


# --------------------------------------------------------------------------
# MERGE
# --------------------------------------------------------------------------
def _check_manifest(d: Path, material: str, comp: str, a: Anchor) -> dict:
    m = json.loads((d / "manifest.json").read_text())
    want = {"material": material, "composition": comp, "wall_geometry": WALL_GEOMETRY,
            "skin_mode": SKIN_MODE, "beam_spot_cm": a.spot_cm, "histories": a.histories}
    bad = {k: (m.get(k), v) for k, v in want.items() if m.get(k) != v}
    if bad:
        raise SystemExit(f"{d}: manifest does not match the plan (got, want): {bad}")
    return m


def _missing(d: Path, material: str, comp: str, wall: float, seeds: int) -> list:
    f0, _ = templates.scorer_csv_names(config.organs_from_reference()[0][0])
    return [rn for sname, s in config.species_for(comp).items()
            for j in range(len(s["nodes_pernuc_mev"]))
            for seed in range(1, seeds + 1)
            for rn in [generate._run_name(material, wall, sname, j, seed)]
            if not (d / "runs" / rn / f"{f0}.csv").exists()]


def build_point(out: Path, material: str, a: Anchor) -> dict:
    """One anchor: base + tail responses, each normalised by this anchor's phi_ff."""
    got = {}
    for part, comp, _seeds in _parts(a):
        d = out / _subdir(a, part)
        m = _check_manifest(d, material, comp, a)
        miss = _missing(d, material, comp, a.wall_gcm2, m["seeds"])
        if miss:
            raise SystemExit(f"{d}: {len(miss)} runs have no output, e.g. {miss[:3]} "
                             f"-- re-run {out}/run_all.sh (it skips finished runs)")
        got[part] = (generate._collect_point(d / "runs", material, a.wall_gcm2,
                                             m["seeds"], comp, a.phi_ff()), m["seeds"])
    return got


def assemble(al: dict, material: str, built: dict, anchors: tuple) -> dict:
    """Candidate kernel: the Al per-element kernel's structure and species metadata,
    the bare anchor copied, every walled anchor replaced by this material's runs."""
    K = copy.deepcopy(al)
    organs = [o for o, _ in config.organs_from_reference()]
    (bare,) = [p for p in K["points"] if p["wall_gcm2"] == 0.0]
    template = K["points"][0]["species"]
    points = [bare]
    for a in anchors:
        pb, sb = built[a.wall_gcm2]["base"]
        pt, st = built[a.wall_gcm2]["tail"]
        species = {}
        for sname, ref in template.items():
            b, t = pb["species"][sname], pt["species"][sname]
            nodes = list(b["nodes_pernuc_mev"]) + list(t["nodes_pernuc_mev"])
            if [float(x) for x in nodes] != [float(x) for x in ref["nodes_pernuc_mev"]]:
                raise SystemExit(f"{sname}: nodes {nodes} != Al per-element "
                                 f"{ref['nodes_pernuc_mev']}")
            sp = {k: copy.deepcopy(ref[k]) for k in ("z", "a", "abundance", "particle",
                                                      "group")}
            sp["nodes_pernuc_mev"] = nodes
            sp["R"] = {o: {q: b["R"][o][q] + t["R"][o][q] for q in ("D", "I")}
                       for o in organs}
            sp["Rsem"] = {o: {q: b["Rsem"][o][q] + t["Rsem"][o][q] for q in ("D", "I")}
                          for o in organs}
            species[sname] = sp
        points.append({"wall_gcm2": a.wall_gcm2, "seeds": sb, "seeds_tail": st,
                       "sem_estimator": "sample", "species": species})
    points.sort(key=lambda p: p["wall_gcm2"])
    K["points"] = points
    meta = K["meta"]
    mat = config.MATERIALS[material]
    meta["description"] = (f"Thin-wall GCR response kernel R=D_organ/Phi_ff, "
                           f"cal_material={material}, 10-ion per-element, shell wall. "
                           f"Built by paper/kernel_material_perelem.py.")
    meta["cal_material"] = material
    meta["areal_grid_gcm2"] = [p["wall_gcm2"] for p in points]
    meta.pop("anchor50_spot45", None)
    meta.pop("promoted", None)
    meta["anchor_illumination"] = [
        {"wall_gcm2": a.wall_gcm2, "beam_spot_cm": a.spot_cm, "histories": a.histories,
         "phi_ff_cm2": a.phi_ff(), "outer_radius_cm": outer_radius_cm(material, a.wall_gcm2),
         "seeds_base_nodes": a.seeds_base, "seeds_tail_nodes": a.seeds_tail}
        for a in anchors]
    meta["bare_anchor"] = (f"0 g/cm2 point copied from {AL_KERNEL.name} "
                           "(no wall: identical TOPAS input).")
    meta["tail_extension"] = dict(meta.get("tail_extension", {}),
                                  seeds=sorted({a.seeds_tail for a in anchors}),
                                  provenance=generate._provenance())
    meta["provenance"] = generate._provenance()
    meta["note"] = (
        f"CAL_MATERIAL={material} ({mat['topas']}, rho={mat['density']:g} g/cm^3): "
        "10-ion per-element kernel (H/He/C/N/O/Ne/Mg/Si/Ca/Fe, base + 20 GeV/n tail "
        "nodes) through the material itself, shell wall, production skin. Each anchor "
        "lit by a spot covering the shell outer radius (anchor_illumination), "
        "histories scaled by (spot/22)^2; R normalised by that anchor's phi_ff. "
        "Compared tool-vs-itself against the Al per-element kernel at identical areal "
        "density (target-blind, no CAL change).")
    return K


def splice(base: dict, new: dict, anchors: tuple) -> dict:
    """`base` (an existing material kernel) with the anchors in `new` added or
    replaced. Every other point and the base metadata are kept as they are."""
    walls = {a.wall_gcm2 for a in anchors}
    if base["meta"].get("cal_material") != new["meta"]["cal_material"]:
        raise SystemExit(f"--into kernel is {base['meta'].get('cal_material')}, "
                         f"not {new['meta']['cal_material']}")
    if base["meta"].get("floor_lift"):
        raise SystemExit("--into kernel is floor-lifted; splice into the vacuum "
                         "(*_prefloor.json) kernel, then re-run the floor probe")
    K = copy.deepcopy(base)
    K["points"] = sorted([p for p in base["points"] if p["wall_gcm2"] not in walls]
                         + [p for p in new["points"] if p["wall_gcm2"] in walls],
                         key=lambda p: p["wall_gcm2"])
    meta = K["meta"]
    meta["areal_grid_gcm2"] = [p["wall_gcm2"] for p in K["points"]]
    ill = [r for r in meta.get("anchor_illumination", []) if r["wall_gcm2"] not in walls]
    ill += [r for r in new["meta"]["anchor_illumination"] if r["wall_gcm2"] in walls]
    meta["anchor_illumination"] = sorted(ill, key=lambda r: r["wall_gcm2"])
    meta["spliced_anchors"] = sorted(walls)
    meta["spliced_provenance"] = new["meta"]["provenance"]
    return K


def merge(material: str, out: Path, seeds50: int | None = None,
          dest: Path | None = None, walls: tuple | None = None,
          into: Path | None = None, all_seeds: int | None = None) -> dict:
    anchors = anchors_for(material, seeds50, walls, all_seeds)
    built = {a.wall_gcm2: build_point(out, material, a) for a in anchors}
    K = assemble(json.loads(AL_KERNEL.read_text()), material, built, anchors)
    if into is not None:
        K = splice(json.loads(Path(into).read_text()), K, anchors)
        dest = dest or Path(into).with_name(
            Path(into).stem + "_anchor" + "_".join(f"{w:g}" for w in sorted(
                a.wall_gcm2 for a in anchors)) + "_candidate.json")
    elif walls is not None:
        raise SystemExit("--walls builds only some anchors; give --into KERNEL to "
                         "splice them into an existing kernel")
    dest = dest or CAND[material]
    dest.write_text(json.dumps(K, indent=2))
    print(f"{material} per-element candidate -> {dest}")
    print(f"  next: .venv/bin/python paper/kernel_material_perelem.py validate "
          f"--material {material}")
    return K


# --------------------------------------------------------------------------
# VALIDATE (tool vs itself)
# --------------------------------------------------------------------------
def _fold_points(K: dict, model_perelement: str, phi_MV: float = 400.0) -> dict:
    """{wall: (E Sv/s, D_eff Gy/s, sem_E Sv/s, {species: E})} per anchor."""
    from lunarsim import dosimetry as dz
    organs = K["meta"]["organs"]
    model = dataclasses.replace(dz.current_model(), lis_form=dz.KERNEL_LIS_FORM,
                                perelement=model_perelement)
    out = {}
    with dz.use_model(model):
        for p in K["points"]:
            f = dz._thinwall_fold_point(p, phi_MV, organs)
            E = sum(w * f["HI"][o] for o, w in organs)
            D = sum(w * f["HD"][o] for o, w in organs)
            out[p["wall_gcm2"]] = (E, D, math.sqrt(f["Evar"]),
                                   {s: v["E_sv_s"] for s, v in f["per_species"].items()})
    return out


def _interp(folded: dict, wall: float, k: int) -> float:
    """dosimetry.fold_gcr_thinwall's interpolation: log-log, linear off a 0 anchor."""
    grid = sorted(folded)
    if wall <= grid[0]:
        return folded[grid[0]][k]
    if wall >= grid[-1]:
        return folded[grid[-1]][k]
    hi = next(g for g in grid if g >= wall)
    lo = grid[grid.index(hi) - 1]
    a, b = folded[lo][k], folded[hi][k]
    if lo > 0 and a > 0 and b > 0:
        t = (math.log(wall) - math.log(lo)) / (math.log(hi) - math.log(lo))
        return math.exp(math.log(a) + t * (math.log(b) - math.log(a)))
    t = (wall - lo) / (hi - lo)
    return a + t * (b - a)


def compare(K: dict, Al: dict, legacy: dict | None = None,
            legacy_al: dict | None = None) -> list:
    """Rows of material/Al ratios at each candidate anchor."""
    fk, fa = _fold_points(K, "perelement"), _fold_points(Al, "perelement")
    fl = fla = None
    if legacy is not None and legacy_al is not None:
        fl, fla = _fold_points(legacy, "none"), _fold_points(legacy_al, "none")
    rows = []
    for w in sorted(fk):
        E, D, sE, spk = fk[w]
        Ea, Da = _interp(fa, w, 0), _interp(fa, w, 1)
        row = {"wall_gcm2": w, "E_ratio": E / Ea, "D_ratio": D / Da,
               "E_rel_sem": sE / E if E else float("nan"),
               "Qbar": E / D if D else float("nan"),
               "Qbar_al": Ea / Da if Da else float("nan"),
               "H_share": spk.get("H", 0.0) / E if E else float("nan")}
        if fl is not None:
            row["E_ratio_legacy"] = _interp(fl, w, 0) / _interp(fla, w, 0)
        rows.append(row)
    return rows


def checks(K: dict, Al: dict, rows: list, material: str) -> list:
    """(name, passed, detail). Material-physics expectations, not external targets."""
    out = []
    bare = [p for p in K["points"] if p["wall_gcm2"] == 0.0]
    al_bare = [p for p in Al["points"] if p["wall_gcm2"] == 0.0]
    same = bool(bare and al_bare and bare[0]["species"] == al_bare[0]["species"])
    out.append(("bare anchor identical to Al", same, "copied 0 g/cm2 point"))
    walled = [r for r in rows if r["wall_gcm2"] > 0]
    noisy = [r for r in walled if not r["E_rel_sem"] < 0.10]
    out.append(("E MC rel SEM < 10% at every walled anchor", not noisy,
                ", ".join(f"{r['wall_gcm2']:g}: {r['E_rel_sem']:.1%}" for r in walled)))
    if material == "polyethylene":
        # Hydrogen-rich: more nuclear fragmentation per g/cm2, less build-up -> at or
        # below Al, advantage growing with depth (legacy 5-ion: 0.97 / 0.83 / 0.64 E).
        ratios = [r["E_ratio"] for r in walled]
        out.append(("poly E <= Al (+2 sigma) at every anchor",
                    all(r["E_ratio"] <= 1 + 2 * r["E_rel_sem"] for r in walled),
                    ", ".join(f"{x:.3f}" for x in ratios)))
        out.append(("poly advantage grows with depth (E ratio falls, within 2 sigma)",
                    all(rb["E_ratio"] <= ra["E_ratio"] * (1 + 2 * math.hypot(
                        ra["E_rel_sem"], rb["E_rel_sem"])) for ra, rb in zip(walled, walled[1:])),
                    " -> ".join(f"{x:.3f}" for x in ratios)))
    elif material == "water":
        # 11% H by mass (CH2 14%): at or below Al, and no better than poly would be.
        out.append(("water E <= Al (+2 sigma) at every anchor",
                    all(r["E_ratio"] <= 1 + 2 * r["E_rel_sem"] for r in walled),
                    ", ".join(f"{r['E_ratio']:.3f}" for r in walled)))
    else:
        # The EVA grid is thin (<= 1 g/cm2): the suit should sit close to Al per g/cm2.
        out.append(("EVA E within 10% of Al at <= 1 g/cm2",
                    all(abs(r["E_ratio"] - 1) <= 0.10 for r in walled),
                    ", ".join(f"{r['E_ratio']:.3f}" for r in walled)))
    return out


def validate(material: str, path: Path | None = None) -> int:
    path = (path or CAND[material]).resolve()
    K = json.loads(path.read_text())
    Al = json.loads(AL_KERNEL.read_text())
    legacy = legacy_al = None
    leg = LEGACY.get(material)
    if leg is not None and leg.exists() and LEGACY_AL.exists():
        legacy = json.loads(leg.read_text())
        legacy_al = json.loads(LEGACY_AL.read_text())
    rows = compare(K, Al, legacy, legacy_al)
    print(f"{material} per-element candidate {path.name} vs {AL_KERNEL.name} "
          f"(phi 400 MV, same areal density; Al interpolated as the GUI fold does)")
    print("   wall   E mat/Al  D mat/Al  E rel SEM  Qbar mat / Al   H share of E"
          + ("   legacy 5-ion E mat/Al" if legacy else ""))
    for r in rows:
        line = (f"  {r['wall_gcm2']:5g}   {r['E_ratio']:8.3f}  {r['D_ratio']:8.3f}  "
                f"{r['E_rel_sem']:9.1%}  {r['Qbar']:5.2f} / {r['Qbar_al']:5.2f}   "
                f"{r['H_share']:10.1%}")
        if "E_ratio_legacy" in r:
            line += f"   {r['E_ratio_legacy']:21.3f}"
        print(line)
    print("\nchecks (tool vs itself; a FAIL is a reason to look, not to refit):")
    res = checks(K, Al, rows, material)
    for name, ok, detail in res:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  [{detail}]")
    if material == "water" or "anchor" in path.stem:
        print("\nthis is a VACUUM kernel: next is the floor probe "
              f"(kernel_floor_probe.py ... --material {material}); only its lifted "
              "output is promoted (user's call).")
    else:
        print(f"\nto ship (user's call): mv {path.relative_to(REPO_ROOT)} "
              f"{DEST[material].relative_to(REPO_ROOT)} and restart the GUI "
              f"(dosimetry loads only the un-suffixed name; delete it to fall back to Al).")
    return 0 if all(ok for _n, ok, _d in res) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mats = sorted(ANCHORS)
    pp = sub.add_parser("plan")
    pp.add_argument("--material", choices=mats)
    pp.add_argument("--seeds50", type=int)
    pp.add_argument("--seeds", type=int,
                    help="base and tail seeds for the --walls anchors")
    pp.add_argument("--walls", type=float, nargs="+")
    pe = sub.add_parser("emit")
    pe.add_argument("--material", choices=mats, required=True)
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--seeds50", type=int)
    pe.add_argument("--seeds", type=int,
                    help="base and tail seeds for the --walls anchors")
    pe.add_argument("--threads", type=int, default=1)
    pe.add_argument("--walls", type=float, nargs="+",
                    help="only these anchors (e.g. an added one)")
    pm = sub.add_parser("merge")
    pm.add_argument("--material", choices=mats, required=True)
    pm.add_argument("--out", type=Path, required=True)
    pm.add_argument("--seeds50", type=int)
    pm.add_argument("--seeds", type=int,
                    help="base and tail seeds for the --walls anchors")
    pm.add_argument("--dest", type=Path)
    pm.add_argument("--walls", type=float, nargs="+")
    pm.add_argument("--into", type=Path,
                    help="splice the --walls anchors into this (vacuum) kernel")
    pv = sub.add_parser("validate")
    pv.add_argument("--material", choices=mats, required=True)
    pv.add_argument("--kernel", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        for m in ([a.material] if a.material else mats):
            print_plan(m, a.seeds50, tuple(a.walls) if a.walls else None, a.seeds)
        return 0
    if a.cmd == "emit":
        emit(a.material, a.out, a.seeds50, a.threads,
             tuple(a.walls) if a.walls else None, a.seeds)
        return 0
    if a.cmd == "merge":
        merge(a.material, a.out, a.seeds50, a.dest,
              tuple(a.walls) if a.walls else None, a.into, a.seeds)
        return 0
    return validate(a.material, a.kernel)


if __name__ == "__main__":
    sys.exit(main())
