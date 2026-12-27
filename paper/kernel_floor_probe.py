#!/usr/bin/env python3
"""Regolith-floor probe for the thin-wall GCR kernel (PC).

Why this exists
---------------
The thin-wall kernel (lunarsim/kernel_gen) is built in a VACUUM world: the shell
and the water phantom float with nothing underneath. A real suit or thin dome
stands on regolith, and GCR striking the ground sends back an albedo field
(mostly neutrons, plus protons and gammas) from below. The flood engine has a
floor and sees it; the kernel does not. The 2026-12-08 review estimated that this
could leave thin/EVA E 5-25% low. The GUI shows only a caveat today. The
GATE_STEP split (1.221 ~ 1.10 engine x 1.11 quantity) and the qbar_breakdown skin
gap (all H/He, flood neutron share of H 0.58) point the same way.

The test
--------
The same production kernel runs (per-element nodes, Al shell, production skin)
with and without a 3-layer mare regolith floor (lunar_environment.txt profile:
22 cm @1.76, 49 cm @2.11, to 300 cm @1.78 g/cm3, Apollo-17 composition), floor
top FLOOR_CM below the phantom centre. Species H and He only (the albedo is
H/He-led; heavies are bracketed in the fold, see below). Anchors 0 / 2.025 / 10 /
20 g/cm2 Al.

Albedo comes from the whole lit ground plane, and the kernel lights only a disc of
radius `spot` around each beam axis. So the floor arm runs at several spots
(45 / 90 / 180 cm). How fast the albedo converges with s depends on how the
ground emits. For a cosine (Lambertian) emitter the share of the infinite-plane
SCALAR flux at height h seen from a disc of radius s is 1 - h/sqrt(h^2+s^2):
0.45 / 0.68 / 0.84 at h = 30 cm. For an isotropic emitter the flux diverges
logarithmically and never converges. (The earlier s^2/(h^2+s^2) here was a flat
plate's irradiance, wrong for a sphere.) The floor sits close to keep s/h large.
(The infinite-plane
albedo does not depend on h. The phantom shadows the ground beneath it more at
small h, so this choice errs LOW.) The no-floor arm runs at every spot too
(cheap: vacuum), so each lift is floor/no-floor at the SAME spot and histories.

Histories scale as (spot/45)^EXP from the production 17 (EXP 1 by default, as in
regolith_spot_probe). The floor arm moves the beam stand-off out so no source disc
sits below the floor top; in vacuum with parallel beams the stand-off changes
nothing else. The no-floor arm keeps production's 200 cm, so at 45 cm it is
byte-identical to the shipped kernel's own runs.

compare folds the measured lift into the material's NO-FLOOR kernel (the *_prefloor.json
baseline; lifting the promoted kernel would count the floor twice) (lift x R, node by
node; the >6 GeV/n tail nodes take the top node's lift) at the probed anchors:
  lo = H/He lifted only (heavies untouched)                -> LOWER bracket
  hi = also heavies, at He's albedo per nucleon x A          -> UPPER bracket
It also prints the closure of every no-floor spot, a node-by-node lift table,
the cosine-emitter extrapolation to an infinite spot (diagnostic only) and what GATE_STEP would become at 19 g/cm2.

TARGET-BLIND / CANDIDATE: no CAL, no flood change, nothing promoted. The shipped
kernel file is only read. Whether a floor correction enters production is the
user's decision.

Usage (PC, in tmux)
-------------------
    .venv/bin/python paper/kernel_floor_probe.py emit --out runs/kernel_floor
    bash runs/kernel_floor/pilot.sh | tee runs/kernel_floor_pilot.log
    .venv/bin/python paper/kernel_floor_probe.py estimate runs/kernel_floor
    bash runs/kernel_floor/run_all.sh | tee runs/kernel_floor.log
    .venv/bin/python paper/kernel_floor_probe.py compare runs/kernel_floor

run_all.sh runs the no-floor arm first, then the floor arm smallest spot first, so a
stopped batch still leaves complete smaller spots; compare uses every complete spot.
Re-running run_all.sh skips runs that already have output.

Top-up (after a first compare): the fold is carried by the high-energy nodes, which
are also the noisiest, so add seeds there only, on both arms:
    .venv/bin/python paper/kernel_floor_probe.py topup runs/kernel_floor
    bash runs/kernel_floor/topup.sh | tee runs/kernel_floor_topup.log
Defaults: H/He nodes >= 4, +16 seeds, spots 90 and 180 cm. New seeds continue past
the arm's maximum; compare then pools every seed each node has.

Candidate kernel (user chose option 2, 2026-12-14): fold the measured 180 cm lift
into a copy of the shipped kernel and print the checks:
    .venv/bin/python paper/kernel_floor_probe.py build runs/kernel_floor

Option B (2026-12-15): poly / EVA measure their OWN floor lift instead of the
transferred Al one. --material picks the profile (PROFILES): sub-gate wall anchors
only (poly 2.025/10, EVA 0.5/1.0), 180 cm spot; the bare 0 point (and poly's 50)
is copied from the shipped material kernel. collect / topup / compare / build read
the material from probe.json:
    .venv/bin/python paper/kernel_floor_probe.py emit --material evasuit --out runs/kernel_floor_eva
    bash runs/kernel_floor_eva/run_all.sh | tee runs/kernel_floor_eva.log
    .venv/bin/python paper/kernel_floor_probe.py topup runs/kernel_floor_eva
    bash runs/kernel_floor_eva/topup.sh | tee runs/kernel_floor_eva_topup.log
    .venv/bin/python paper/kernel_floor_probe.py build runs/kernel_floor_eva
(same with --material polyethylene --out runs/kernel_floor_poly). build writes
*_poly_floor_candidate.json / *_eva_floor_candidate.json and prints measured vs
transferred lift; promotion stays the user's call.
writes lunarsim/data/gcr_thinwall_kernel_perelem_floor_candidate.json (meta.floor_lift
records spot, seeds, rules). Probed anchors are lifted; the 50 g/cm2 anchor (beyond
the 19 g/cm2 gate, not probed) stays exactly as shipped. Node lifts with relative SEM
> 0.30 (near-zero low-energy doses behind thick walls) are replaced by the
inverse-variance mean of the measured nodes. `check` re-prints the comparison from
the committed candidate (laptop-safe: needs no runs/).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lunarsim.kernel_gen import config, generate, templates  # noqa: E402

MATERIAL = "aluminium"
COMPOSITION = "perelement"
SPECIES = ("H", "He")
ANCHORS = (0.0, 2.025, 10.0, 20.0)
SPOTS = (45.0, 90.0, 180.0)
BASE_SPOT_CM = 45.0
BASE_HISTORIES = 17          # production per-element kernel (spot 45)
HIST_EXP = 1.0
SEEDS = 8
FLOOR_CM = 30.0              # floor top below the phantom centre
FLOOR_HL_CM = 1000.0         # floor half-width (grazing-ring footprint at 180 cm ~840)
DISC_MARGIN_CM = 5.0         # lowest source-disc point stays this far above the floor
SKIN_MODE = "phantom"
SHIPPED = REPO_ROOT / "lunarsim" / "data" / "gcr_thinwall_kernel_perelem.json"
SECONDS_PER_YEAR = 365.25 * 86400.0

# lunar_environment.txt, mare site: (name, density, top depth, bottom depth) in cm
REGOLITH_LAYERS = (("LunarReg176", 1.76, 0.0, 22.0),
                   ("LunarReg211", 2.11, 22.0, 71.0),
                   ("LunarReg178", 1.78, 71.0, 300.0))
MARE_COMPONENTS = ('8 "Oxygen" "Sodium" "Magnesium" "Aluminum" "Silicon" '
                   '"Calcium" "Titanium" "Iron"')
MARE_FRACTIONS = "8 0.4197 0.0026 0.0604 0.0642 0.1920 0.0788 0.0509 0.1313"


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def use_material(name: str) -> str:
    """Point the probe at a wall material (aluminium / polyethylene / evasuit); returns
    the previous one. The run names, shell radii and collect all follow MATERIAL."""
    global MATERIAL
    if name not in config.MATERIALS:
        raise SystemExit(f"unknown material {name!r}")
    prev, MATERIAL = MATERIAL, name
    return prev


def _probe_json(out: Path) -> dict:
    """probe.json, with the probe's material switched on (old Al probes have no key)."""
    probe = json.loads((Path(out) / "probe.json").read_text())
    use_material(probe.get("material", "aluminium"))
    return probe


def histories(spot: float, exp: float = HIST_EXP) -> int:
    return max(1, round(BASE_HISTORIES * (spot / BASE_SPOT_CM) ** exp))


def phi_ff(spot: float, exp: float = HIST_EXP) -> float:
    return templates.phi_ff(spot, histories(spot, exp))


def shell_r_out_cm(depth: float) -> float:
    return config.WALL_RMIN_CM + depth / config.MATERIALS[MATERIAL]["density"]


def _max_zenith_deg() -> float:
    return max(t for _p, t in templates._ring_directions(config.RINGS, config.AZIMUTH))


def beam_radius_cm(spot: float, floor_cm: float | None) -> float:
    """Source stand-off. No floor: production's BEAM_RADIUS_CM. With a floor: the
    smallest round stand-off >= production that keeps the lowest point of every
    source disc DISC_MARGIN_CM above the floor top (grazing ring is the binding one)."""
    r0 = config.BEAM_RADIUS_CM
    if floor_cm is None:
        return r0
    th = math.radians(_max_zenith_deg())
    need = (spot * math.sin(th) - floor_cm + DISC_MARGIN_CM) / math.cos(th)
    return max(r0, 50.0 * math.ceil(need / 50.0))


def world_half_cm(spot: float, floor_cm: float | None) -> float:
    r = beam_radius_cm(spot, floor_cm)
    if floor_cm is None:
        return r + 50.0                       # production value
    bottom = floor_cm + REGOLITH_LAYERS[-1][3]
    return max(r + spot, FLOOR_HL_CM, bottom) + 50.0


def _sub_once(txt: str, pattern: str, repl: str) -> str:
    new, n = re.subn(pattern, repl, txt, flags=re.M)
    if n != 1:
        raise RuntimeError(f"expected one match for {pattern!r}, got {n}")
    return new


def floor_block(floor_cm: float) -> list:
    L = ["", "# ---- regolith floor (paper/kernel_floor_probe.py) ----",
         f"# mare 3-layer profile of lunar_environment.txt, top {floor_cm:g} cm below "
         "the phantom centre"]
    for name, rho, _top, _bot in REGOLITH_LAYERS:
        L += [f's:Ma/{name}/State       = "Solid"',
              f"d:Ma/{name}/Density     = {rho:.2f} g/cm3",
              f"sv:Ma/{name}/Components = {MARE_COMPONENTS}",
              f"uv:Ma/{name}/Fractions  = {MARE_FRACTIONS}"]
    for i, (name, _rho, top, bot) in enumerate(REGOLITH_LAYERS, 1):
        g = f"FloorL{i}"
        L += [f's:Ge/{g}/Type     = "TsBox"',
              f's:Ge/{g}/Parent   = "World"',
              f's:Ge/{g}/Material = "{name}"',
              f"d:Ge/{g}/HLX      = {FLOOR_HL_CM:.1f} cm",
              f"d:Ge/{g}/HLY      = {FLOOR_HL_CM:.1f} cm",
              f"d:Ge/{g}/HLZ      = {(bot - top) / 2:.2f} cm",
              f"d:Ge/{g}/TransZ   = {-(floor_cm + (top + bot) / 2):.2f} cm",
              f'b:Ge/{g}/Invisible = "true"']
    return L


def build_run(depth: float, species: str, node: int, seed: int, spot: float,
              floor_cm: float | None, exp: float = HIST_EXP, threads: int = 1) -> str:
    """Production kernel run text; with floor_cm, a regolith floor is added and the
    world / stand-off are enlarged to hold it. floor_cm None returns the
    production template unchanged (45 cm spot = the shipped kernel's own run)."""
    txt = templates.build_param_file(MATERIAL, depth, species, node, seed, threads,
                                     COMPOSITION, "shell", beam_spot_cm=spot,
                                     histories=histories(spot, exp),
                                     skin_mode=SKIN_MODE)
    if floor_cm is None:
        return txt
    if floor_cm <= shell_r_out_cm(depth):
        raise ValueError(f"floor {floor_cm:g} cm cuts the {depth:g} g/cm2 shell "
                         f"(R_out {shell_r_out_cm(depth):.1f} cm)")
    w = world_half_cm(spot, floor_cm)
    for ax in ("HLX", "HLY", "HLZ"):
        txt = _sub_once(txt, rf"^d:Ge/World/{ax}\s*=.*$",
                        f"d:Ge/World/{ax}       = {w:.1f} cm")
    txt = _sub_once(txt, r"^d:Ge/BeamRadius\s*=.*$",
                    f"d:Ge/BeamRadius = {beam_radius_cm(spot, floor_cm):.1f} cm")
    return txt + "\n".join(floor_block(floor_cm)) + "\n"


# --------------------------------------------------------------------------
# EMIT
# --------------------------------------------------------------------------
def arm_name(floor: bool, spot: float) -> str:
    return f"{'floor' if floor else 'nofloor'}_s{spot:g}"


def _nodes(species: str) -> int:
    return len(config.species_for(COMPOSITION)[species]["nodes_pernuc_mev"])


def _emit_arm(d: Path, floor_cm: float | None, spot: float, anchors, seeds: int,
              exp: float, threads: int) -> int:
    runs = d / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    man = {"material": MATERIAL, "composition": COMPOSITION, "wall_geometry": "shell",
           "skin_mode": SKIN_MODE, "species": list(SPECIES), "floor_cm": floor_cm,
           "beam_spot_cm": spot, "histories": histories(spot, exp), "hist_exp": exp,
           "phi_ff_cm2": phi_ff(spot, exp),
           "beam_radius_cm": beam_radius_cm(spot, floor_cm),
           "world_half_cm": world_half_cm(spot, floor_cm), "seeds": seeds,
           "grid_gcm2": list(anchors), "provenance": generate._provenance(), "runs": []}
    for depth in anchors:
        for sname in SPECIES:
            for j in range(_nodes(sname)):
                for seed in range(1, seeds + 1):
                    rn = generate._run_name(MATERIAL, depth, sname, j, seed)
                    (runs / rn).mkdir(exist_ok=True)
                    (runs / rn / "run.txt").write_text(
                        build_run(depth, sname, j, seed, spot, floor_cm, exp, threads))
                    man["runs"].append({"name": rn, "wall_gcm2": depth,
                                        "species": sname, "node": j, "seed": seed})
    (d / "manifest.json").write_text(json.dumps(man, indent=2))
    _write_runner(d)
    return len(man["runs"])


def _write_runner(d: Path) -> None:
    """Like generate._write_runner, but skips runs that already have output."""
    f0, _ = templates.scorer_csv_names(config.organs_from_reference()[0][0])
    s = d / "run_all.sh"
    s.write_text(
        "#!/usr/bin/env bash\n"
        "# One arm of the kernel floor probe. Single-thread runs, NPROC at a time;\n"
        "# runs with output already present are skipped (safe to re-run).\n"
        "set -uo pipefail\n"
        ': "${TOPAS_G4_DATA_DIR:?set TOPAS_G4_DATA_DIR to your G4Data dir}"\n'
        'export TOPAS=${TOPAS:-$HOME/topas/bin/topas}\n'
        'NPROC=${NPROC:-$(nproc)}\n'
        'cd "$(dirname "$0")/runs"\n'
        f'todo=$(for r in */; do r=${{r%/}}; [ -s "$r/{f0}.csv" ] || echo "$r"; done)\n'
        'echo "$(basename "$(dirname "$PWD")"): $(echo "$todo" | grep -c .) runs to do,'
        ' $NPROC at a time..."\n'
        "echo \"$todo\" | grep . | xargs -P \"$NPROC\" -I{} bash -c '\n"
        '  cd "{}" && "'"$TOPAS"'" run.txt > topas.log 2>&1 \\\n'
        '    && echo "ok  {}" || echo "FAIL {} (see runs/{}/topas.log)"\n'
        "'\n"
        'echo "arm complete."\n')
    s.chmod(0o755)


def _write_pilot(out: Path, spot: float, depth: float) -> None:
    """Times one seed of every H/He node, floor arm, largest spot."""
    arm = arm_name(True, spot)
    names = [generate._run_name(MATERIAL, depth, s, j, 1)
             for s in SPECIES for j in range(_nodes(s))]
    p = out / "pilot.sh"
    p.write_text(
        "#!/usr/bin/env bash\n"
        f"# Timing pilot: seed 1 of every H/He node, {arm}, {depth:g} g/cm2.\n"
        "# Writes seconds per run to pilot_times.txt for `estimate`. Its outputs are\n"
        "# real runs of the batch, so run_all.sh later skips them.\n"
        "set -uo pipefail\n"
        ': "${TOPAS_G4_DATA_DIR:?set TOPAS_G4_DATA_DIR to your G4Data dir}"\n'
        'export TOPAS=${TOPAS:-$HOME/topas/bin/topas}\n'
        'here="$(cd "$(dirname "$0")" && pwd)"\n'
        "export here  # read inside the xargs bash -c below\n"
        ': > "$here/pilot_times.txt"\n'
        f'cd "$here/{arm}/runs"\n'
        f'printf "%s\\n" {" ".join(names)} | xargs -P "${{NPROC:-$(nproc)}}" -I{{}} '
        "bash -c '\n"
        '  t0=$(date +%s); cd "{}" && "'"$TOPAS"'" run.txt > topas.log 2>&1 \\\n'
        '    && echo "{} $(( $(date +%s) - t0 ))" >> "'"$here"'/pilot_times.txt" \\\n'
        '    && echo "ok  {}" || echo "FAIL {}"\n'
        "'\n"
        'echo "pilot done; now: .venv/bin/python paper/kernel_floor_probe.py estimate '
        '$here"\n')
    p.chmod(0o755)


def emit(out: Path, anchors=None, spots=None, seeds: int = SEEDS,
         floor_cm: float | None = None, exp: float = HIST_EXP, threads: int = 1,
         material: str = "aluminium", baseline: Path | None = None) -> dict:
    """baseline overrides the profile's no-floor kernel (e.g. a vacuum kernel with a
    new anchor spliced in); it is recorded in probe.json and build/check use it."""
    use_material(material)
    prof = PROFILES[material]
    base = Path(baseline) if baseline is not None else Path(prof["baseline"])
    if not base.exists():
        raise SystemExit(f"baseline kernel {base} not found")
    if floor_cm is None:
        floor_cm = float(prof.get("floor_cm", FLOOR_CM))
    anchors = [float(a) for a in (anchors if anchors is not None else prof["anchors"])]
    missing = [a for a in anchors if a not in _kernel_anchors(base)]
    if missing:
        raise SystemExit(f"anchors {missing} are not points of {base.name}")
    spots = sorted(float(s) for s in (spots if spots is not None else prof["spots"]))
    for depth in anchors:
        if shell_r_out_cm(depth) >= min(spots):
            raise SystemExit(f"shell R_out {shell_r_out_cm(depth):.1f} cm >= "
                             f"{min(spots):g} cm spot")
        if floor_cm <= shell_r_out_cm(depth):
            raise SystemExit(f"floor {floor_cm:g} cm cuts the {depth:g} g/cm2 shell")
    n = {}
    for spot in spots:
        n[arm_name(False, spot)] = _emit_arm(out / arm_name(False, spot), None, spot,
                                             anchors, seeds, exp, threads)
    for spot in spots:
        n[arm_name(True, spot)] = _emit_arm(out / arm_name(True, spot), floor_cm, spot,
                                            anchors, seeds, exp, threads)
    order = list(n)                       # no-floor arms first, then floor small->large
    top = out / "run_all.sh"
    top.write_text("#!/usr/bin/env bash\n"
                   "# Kernel floor probe: no-floor arms, then floor arms small->large spot.\n"
                   "set -uo pipefail\n"
                   'here="$(cd "$(dirname "$0")" && pwd)"\n'
                   + "".join(f'bash "$here/{a}/run_all.sh"\n' for a in order))
    top.chmod(0o755)
    (out / "probe.json").write_text(json.dumps(
        {"material": material, "anchors": list(anchors), "spots": spots, "seeds": seeds,
         "floor_cm": floor_cm, "baseline": str(base),
         "hist_exp": exp, "species": list(SPECIES), "arms": order}, indent=2))
    _write_pilot(out, spots[-1], 2.025 if 2.025 in anchors else anchors[0])
    print(f"kernel floor probe -> {out}")
    print(f"  floor top {floor_cm:g} cm below phantom centre, anchors "
          f"{', '.join(f'{a:g}' for a in anchors)} g/cm2 {material}, {seeds} seeds, H/He")
    for a in order:
        m = json.loads((out / a / "manifest.json").read_text())
        print(f"  {a:14s} {n[a]:5d} runs  hist {m['histories']:3d}  stand-off "
              f"{m['beam_radius_cm']:g} cm  world +-{m['world_half_cm']:g} cm")
    print(f"  total {sum(n.values())} runs")
    return n


# --------------------------------------------------------------------------
# ESTIMATE (after pilot.sh)
# --------------------------------------------------------------------------
def estimate(out: Path, nproc: int | None = None) -> float:
    import os
    probe = _probe_json(out)
    t_file = out / "pilot_times.txt"
    times = {}
    for row in t_file.read_text().splitlines():
        parts = row.split()
        if len(parts) == 2:
            times[parts[0]] = float(parts[1])
    if not times:
        raise SystemExit(f"{t_file}: no timings (did pilot.sh finish?)")
    nproc = nproc or os.cpu_count() or 1
    smax = max(probe["spots"])
    h_max = histories(smax, probe["hist_exp"])
    # seconds per node at the largest spot; floor cost ~ histories, anchors alike
    sum_node = sum(times.values())
    n_nodes = sum(_nodes(s) for s in SPECIES)
    if len(times) < n_nodes:
        print(f"note: {len(times)}/{n_nodes} pilot runs timed; scaling up")
        sum_node *= n_nodes / len(times)
    hist_frac = sum(histories(s, probe["hist_exp"]) for s in probe["spots"]) / h_max
    cpu = sum_node * hist_frac * len(probe["anchors"]) * probe["seeds"]
    wall_h = cpu / nproc / 3600.0
    print(f"pilot: {len(times)} runs at {smax:g} cm spot, slowest {max(times.values()):.0f} s,"
          f" sum {sum(times.values()):.0f} s")
    print(f"floor arms: ~{cpu / 3600:.1f} CPU-h -> ~{wall_h:.1f} h wall on {nproc} cores "
          "(no-floor arms are vacuum runs, minutes)")
    print("(anchors are taken as equally costly; thicker walls cost slightly more)")
    return wall_h


# --------------------------------------------------------------------------
# COLLECT
# --------------------------------------------------------------------------
def _missing(d: Path, m: dict) -> list:
    f0, _ = templates.scorer_csv_names(config.organs_from_reference()[0][0])
    return [r["name"] for r in m["runs"]
            if not (d / "runs" / r["name"] / f"{f0}.csv").exists()]


def collect_arm(d: Path) -> dict | None:
    """{depth: {species: {R, Rsem}}} at the arm's own phi_ff, or None if incomplete."""
    m = json.loads((d / "manifest.json").read_text())
    if _missing(d, m):
        return None
    got = {}
    for depth in m["grid_gcm2"]:
        pt = generate._collect_point(d / "runs", MATERIAL, depth,
                                     m.get("seeds_max", m["seeds"]),
                                     COMPOSITION, m["phi_ff_cm2"])
        got[float(depth)] = {s: {"R": pt["species"][s]["R"],
                                 "Rsem": pt["species"][s]["Rsem"]} for s in SPECIES}
    return got


def collect(out: Path) -> dict:
    probe = _probe_json(out)
    res = {"probe": probe, "nofloor": {}, "floor": {}, "incomplete": []}
    for spot in probe["spots"]:
        for floor in (False, True):
            a = arm_name(floor, spot)
            c = collect_arm(out / a)
            if c is None:
                m = json.loads((out / a / "manifest.json").read_text())
                res["incomplete"].append(f"{a} ({len(_missing(out / a, m))} missing)")
            else:
                res["floor" if floor else "nofloor"][spot] = c
    return res


# --------------------------------------------------------------------------
# FOLD (lift applied to the shipped kernel)
# --------------------------------------------------------------------------
def _ratio(num, den, snum, sden):
    if num <= 0 or den <= 0:
        return 1.0, 0.0
    r = num / den
    return r, r * math.hypot(snum / num, sden / den)


def _lifts(num: dict, den: dict, organs) -> dict:
    """{organ: {q: [(L, sL) per base node]}} for one species."""
    return {o: {q: [_ratio(a, b, sa, sb) for a, b, sa, sb in
                    zip(num["R"][o][q], den["R"][o][q],
                        num["Rsem"][o][q], den["Rsem"][o][q])]
                for q in ("D", "I")} for o in organs}


def _interp_loge(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            f = (math.log(x) - math.log(xs[i - 1])) / (math.log(xs[i]) - math.log(xs[i - 1]))
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[-1]


def _ok(l: float, s: float, rel_max: float) -> bool:
    return l > 0 and s > 0 and s / l <= rel_max


def _ivmean(good: list) -> tuple:
    """Inverse-variance mean of [(L, sL)], sigma = SEM (+) weighted scatter."""
    w = [1.0 / (s * s) for _, s in good]
    m = sum(wi * l for wi, (l, _) in zip(w, good)) / sum(w)
    sm = 1.0 / math.sqrt(sum(w))
    spread = (math.sqrt(sum(wi * (l - m) ** 2 for wi, (l, _) in zip(w, good)) / sum(w))
              if len(good) > 1 else 0.0)
    return m, math.hypot(sm, spread)


def _regularise(L: dict, rel_max: float, stats: dict | None = None,
                pooled: dict | None = None) -> dict:
    """Replace node lifts measured worse than rel_max (relative SEM; or a zero
    denominator).

    With pooled ({q: [(L, sL) per node]}, the wT-weighted lift over all organs), a
    bad organ node takes the POOLED lift at the SAME node (same energy), or, if that
    is also badly measured, the inverse-variance mean of the well-measured pooled
    nodes. This keeps the energy dependence of the albedo and never lets one noisy
    node of a small organ stand in for all of them (first PC build: core, wT 0.32,
    had a single good node, 2.02 at 20 g/cm2 / 0.57 at 2.025, copied to every node).
    Without pooled: inverse-variance mean of the organ's own good nodes."""
    fallback = {}
    if pooled is not None:
        for q, lst in pooled.items():
            good = [(l, s) for l, s in lst if _ok(l, s, rel_max)]
            mean = _ivmean(good) if good else None
            fallback[q] = [(l, s) if _ok(l, s, rel_max) else mean for l, s in lst]
    out = {}
    for o, qd in L.items():
        out[o] = {}
        for q, lst in qd.items():
            good = [(l, s) for l, s in lst if _ok(l, s, rel_max)]
            own = _ivmean(good) if good else None
            new = []
            for j, (l, s) in enumerate(lst):
                if _ok(l, s, rel_max):
                    new.append((l, s))
                else:
                    fb = fallback.get(q)
                    rep = (fb[j] if fb is not None and j < len(fb) else None) or own
                    new.append(rep if rep is not None else (l, s))
                    if stats is not None and rep is not None:
                        stats["replaced"] = stats.get("replaced", 0) + 1
                if stats is not None:
                    stats["nodes"] = stats.get("nodes", 0) + 1
            out[o][q] = new
    return out


def lifted_kernel(K: dict, num: dict, den: dict, heavies: bool,
                  rel_max: float | None = None, stats: dict | None = None) -> dict:
    """Copy of the shipped kernel K with, at each depth in num, H/He R scaled by
    num/den node by node (tail nodes take the top base node's lift), and if heavies,
    each heavier species given He's albedo per nucleon x A, i.e.
    dR_X(E) = A_X * (L_He(E) - 1) * R_He(E) / 4 at the same MeV/n.
    rel_max: regularise badly measured node lifts first (see _regularise)."""
    K = copy.deepcopy(K)
    organs = [o for o, _ in config.organs_from_reference()]
    for p in K["points"]:
        depth = float(p["wall_gcm2"])
        if depth not in num:
            continue
        he_alb = None
        for sname in SPECIES:
            sp = p["species"][sname]
            L = _lifts(num[depth][sname], den[depth][sname], organs)
            if rel_max is not None:
                pooled = {q: node_lifts(num[depth][sname], den[depth][sname], q)
                          for q in ("D", "I")}
                L = _regularise(L, rel_max, stats, pooled)
            for o in organs:
                for q in ("D", "I"):
                    Lq = L[o][q]
                    for j in range(len(sp["R"][o][q])):
                        lj, slj = Lq[min(j, len(Lq) - 1)]
                        r, sr = sp["R"][o][q][j], sp["Rsem"][o][q][j]
                        sp["R"][o][q][j] = r * lj
                        sp["Rsem"][o][q][j] = math.hypot(sr * lj, r * slj)
            if sname == "He":
                nb = len(L[organs[0]]["D"])
                e = sp["nodes_pernuc_mev"][:nb]
                he_alb = {o: {q: (e, [(sp["R"][o][q][j] - sp["R"][o][q][j]
                                       / L[o][q][j][0]) / sp["a"] for j in range(nb)])
                              for q in ("D", "I")} for o in organs}
        if not heavies or he_alb is None:
            continue
        for sname, sp in p["species"].items():
            if sname in SPECIES:
                continue
            for o in organs:
                for q in ("D", "I"):
                    e, a_n = he_alb[o][q]
                    for j, ej in enumerate(sp["nodes_pernuc_mev"]):
                        sp["R"][o][q][j] += sp["a"] * _interp_loge(ej, e, a_n)
    return K


def fold(K: dict | None, depths, phi: float = 400.0) -> dict:
    """{depth: {E, sem, skin, E_H, E_He}} in mSv/yr folding K (None = shipped)."""
    import contextlib
    import tempfile
    from lunarsim import dosimetry as D
    from paper import qbar_breakdown as QB
    from paper.tail_vs_flood import perelem_kernel
    out = {}
    with contextlib.ExitStack() as st:
        if K is not None:
            tmp = Path(st.enter_context(tempfile.TemporaryDirectory())) / "k.json"
            tmp.write_text(json.dumps(K))
            st.enter_context(perelem_kernel(tmp))
        for ad in depths:
            f = D.fold_gcr_thinwall(QB.al_dome(ad), phi)
            y = SECONDS_PER_YEAR * 1e3
            skin = next(r["doseeq_sv_s"] for r in f["rows"] if r["shell"] == "skin")
            out[ad] = {"E": f["E_sv_s"] * y, "sem": f["sem_E_sv_s"] * y, "skin": skin * y,
                       "Qskin": _qbar(f, "skin"),
                       "E_H": f["per_species"]["H"]["E_sv_s"] * y,
                       "E_He": f["per_species"]["He"]["E_sv_s"] * y}
    return out


def ship_as_arm(K: dict, depths) -> dict:
    """The shipped kernel's H/He base-node R/Rsem in collect_arm's layout."""
    organs = [o for o, _ in config.organs_from_reference()]
    got = {}
    for p in K["points"]:
        d = float(p["wall_gcm2"])
        if d not in depths:
            continue
        got[d] = {}
        for s in SPECIES:
            nb = _nodes(s)
            sp = p["species"][s]
            got[d][s] = {k: {o: {q: sp[k][o][q][:nb] for q in ("D", "I")} for o in organs}
                         for k in ("R", "Rsem")}
    return got


def cosine_share(h: float, s: float) -> float:
    """Share of an infinite cosine-emitting plane's scalar flux at height h that
    comes from a disc of radius s directly below."""
    return 1.0 - h / math.sqrt(h * h + s * s)


def node_lifts(num: dict, den: dict, q: str = "I") -> list:
    """[(L, sL)] per base node: wT-weighted floor/no-floor ratio of quantity q
    (I = dose equivalent, D = absorbed)."""
    organs = config.organs_from_reference()
    out = []
    for j in range(len(num["R"][organs[0][0]]["I"])):
        a = sum(w * num["R"][o][q][j] for o, w in organs)
        b = sum(w * den["R"][o][q][j] for o, w in organs)
        sa = math.sqrt(sum((w * num["Rsem"][o][q][j]) ** 2 for o, w in organs))
        sb = math.sqrt(sum((w * den["Rsem"][o][q][j]) ** 2 for o, w in organs))
        out.append(_ratio(a, b, sa, sb))
    return out


def node_table(res: dict, spots, anchors) -> None:
    print("\nnode-by-node lift, wT-weighted H (floor / no-floor, same spot); "
          "'*' = >2 sigma from that row's mean. Tail nodes (>6 GeV/n) inherit the last one.")
    for ad in anchors:
        print(f"  {ad:g} g/cm2")
        for sp in SPECIES:
            for s in spots:
                L = node_lifts(res["floor"][s][ad][sp], res["nofloor"][s][ad][sp])
                good = [(x, e) for x, e in L if e > 0]
                if good:
                    wsum = sum(1 / e ** 2 for _, e in good)
                    m = sum(x / e ** 2 for x, e in good) / wsum
                else:
                    m = 1.0
                cells = " ".join(f"{x:5.2f}{'*' if e > 0 and abs(x - m) > 2 * e else ' '}"
                                 f"({e:.2f})" for x, e in L)
                print(f"    {sp:2} s={s:<4g} mean {m:5.3f} | {cells}")


def compare(out: Path, phi: float = 400.0, baseline: Path | None = None) -> dict:
    """Lift against the material's no-floor (pre-floor) kernel: `ship` below is that
    baseline, so a promoted kernel is never lifted twice."""
    from lunarsim import headline_context as HC
    res = collect(out)
    probe = res["probe"]
    use_material(probe.get("material", "aluminium"))
    prof = PROFILES[MATERIAL]
    anchors = [float(a) for a in probe["anchors"]]
    h = float(probe["floor_cm"])
    K = json.loads(Path(baseline or prof["baseline"]).read_text())
    if res["incomplete"]:
        print("incomplete arms (skipped): " + ", ".join(res["incomplete"]))
    ship = fold(K, anchors, phi)
    print(f"\nkernel floor probe, {MATERIAL} shell, phi {phi:g} MV, floor top {h:g} cm "
          "below the phantom centre (E, skin mSv/yr); 'ship' = the no-floor kernel "
          f"{Path(baseline or prof['baseline']).name}")

    nf = res["nofloor"]
    if nf:
        print("\nclosure: no-floor arm at each spot vs shipped kernel (expect ~1; the "
              "spread at 90/180 cm calibrates their noise)")
        for s0 in sorted(nf):
            cl = fold(lifted_kernel(K, nf[s0], ship_as_arm(K, anchors), False), anchors, phi)
            print(f"  s={s0:g} cm: " + "  ".join(
                f"{ad:g}: {cl[ad]['E'] / ship[ad]['E']:.3f}+-{cl[ad]['sem'] / ship[ad]['E']:.3f}"
                for ad in anchors))

    spots = [s for s in sorted(res["floor"]) if s in nf]
    rows = {}
    for s in spots:
        lo = fold(lifted_kernel(K, res["floor"][s], nf[s], False), anchors, phi)
        hi = fold(lifted_kernel(K, res["floor"][s], nf[s], True), anchors, phi)
        rows[s] = (lo, hi)
    if not rows:
        print("\nno spot has both arms complete yet")
        return {"shipped": ship, "rows": rows, "incomplete": res["incomplete"]}

    print("\nE with floor / shipped E  (lo = H/He only, hi = + heavies per nucleon)")
    print(f"{'g/cm2':>6} {'ship E':>7} | " + " | ".join(
        f"{f's={s:g}cm lo':>11} {'hi':>6} {'+-':>5} {'skin':>5} {'H':>5} {'He':>5}"
        for s in spots))
    for ad in anchors:
        cells = []
        for s in spots:
            lo, hi = rows[s]
            b = ship[ad]
            cells.append(f"{lo[ad]['E'] / b['E']:11.3f} {hi[ad]['E'] / b['E']:6.3f} "
                         f"{lo[ad]['sem'] / b['E']:5.3f} {lo[ad]['skin'] / b['skin']:5.3f} "
                         f"{lo[ad]['E_H'] / b['E_H']:5.3f} {lo[ad]['E_He'] / b['E_He']:5.3f}")
        print(f"{ad:6g} {ship[ad]['E']:7.1f} | " + " | ".join(cells))
    print("  (+- = fold SEM of the lifted E / shipped E, MC only; skin/H/He are the 'lo' fold)")

    node_table(res, spots, anchors)

    smax = spots[-1]
    share = {s: cosine_share(h, s) for s in spots}
    print(f"\ncosine-emitter extrapolation from the {smax:g} cm spot (share "
          f"1-h/sqrt(h^2+s^2) = {share[smax]:.3f}; DIAGNOSTIC, an isotropic ground "
          "never converges):")
    for ad in anchors:
        lo, hi = rows[smax]
        xlo = (lo[ad]["E"] / ship[ad]["E"] - 1) / share[smax]
        xhi = (hi[ad]["E"] / ship[ad]["E"] - 1) / share[smax]
        pred = "  ".join(f"pred@{s:g} {1 + xlo * share[s]:.3f} "
                         f"meas {rows[s][0][ad]['E'] / ship[ad]['E']:.3f}"
                         for s in spots[:-1])
        print(f"  {ad:6g} g/cm2: lift lo {1 + xlo:.3f}  hi {1 + xhi:.3f}   {pred}")
    print("  model check: if the smaller spots measure well BELOW pred, the largest spot"
          " likely drew high (or the ground is not cosine-like).")

    g = float(getattr(HC, "GATE_STEP", float("nan")))
    if MATERIAL == "aluminium" and 10.0 in anchors and 20.0 in anchors:
        lo, hi = rows[smax]
        f19 = {k: fold(lifted_kernel(K, res["floor"][smax], nf[smax], k == "hi"),
                       [19.0], phi)[19.0]["E"] for k in ("lo", "hi")}
        e19 = fold(json.loads(SHIPPED.read_text()), [19.0], phi)[19.0]["E"]
        print(f"\nE@19 (10 & 20 anchors lifted, {smax:g} cm spot): shipped {e19:.1f} -> "
              f"lo {f19['lo']:.1f} / hi {f19['hi']:.1f}")
        print(f"GATE_STEP {g:.3f} -> lo {g * e19 / f19['lo']:.3f} / hi "
              f"{g * e19 / f19['hi']:.3f} vs the shipped kernel (same flood numerator).")
    print("\nCANDIDATE / diagnostic only: shipped kernel and CAL untouched.")
    return {"shipped": ship, "rows": rows, "incomplete": res["incomplete"]}


# --------------------------------------------------------------------------
# TOP-UP (extra seeds on the dose-carrying high-energy nodes)
# --------------------------------------------------------------------------
TOPUP_SPOTS = (90.0, 180.0)
TOPUP_NODES_FROM = 4
TOPUP_EXTRA = 16


def topup(out: Path, spots=None, nodes_from: int = TOPUP_NODES_FROM,
          extra: int = TOPUP_EXTRA, threads: int = 1) -> dict:
    """Add `extra` new seeds to H/He nodes >= nodes_from, all anchors, both arms, at
    each spot. Seeds continue past the arm's current maximum, so nothing is redone;
    collect pools every seed a node has (other nodes keep their original seeds)."""
    probe = _probe_json(out)
    if spots is None:                     # the probe's own spots among the defaults
        spots = [x for x in probe["spots"] if float(x) in TOPUP_SPOTS]
    spots = sorted(float(x) for x in spots)
    bad = [x for x in spots if x not in [float(y) for y in probe["spots"]]]
    if bad:
        raise SystemExit(f"spots {bad} not in this probe ({probe['spots']})")
    exp, floor_cm = float(probe["hist_exp"]), float(probe["floor_cm"])
    added, order = {}, []
    for floor in (False, True):
        for spot in spots:
            a = arm_name(floor, spot)
            d = out / a
            m = json.loads((d / "manifest.json").read_text())
            s0 = int(m.get("seeds_max", m["seeds"]))
            have = {r["name"] for r in m["runs"]}
            n = 0
            for depth in m["grid_gcm2"]:
                for sname in SPECIES:
                    for j in range(nodes_from, _nodes(sname)):
                        for seed in range(s0 + 1, s0 + extra + 1):
                            rn = generate._run_name(MATERIAL, depth, sname, j, seed)
                            if rn in have:
                                continue
                            (d / "runs" / rn).mkdir(parents=True, exist_ok=True)
                            (d / "runs" / rn / "run.txt").write_text(build_run(
                                float(depth), sname, j, seed, spot,
                                floor_cm if floor else None, exp, threads))
                            m["runs"].append({"name": rn, "wall_gcm2": depth,
                                              "species": sname, "node": j,
                                              "seed": seed, "topup": True})
                            n += 1
            m["seeds_max"] = s0 + extra
            m.setdefault("topups", []).append(
                {"nodes_from": nodes_from, "seeds": [s0 + 1, s0 + extra]})
            (d / "manifest.json").write_text(json.dumps(m, indent=2))
            _write_runner(d)
            added[a] = n
            order.append(a)
    t = out / "topup.sh"
    t.write_text("#!/usr/bin/env bash\n"
                 "# Kernel floor probe top-up: extra seeds on the high-energy nodes.\n"
                 "# Arm runners skip finished runs, so this is safe to stop and re-run.\n"
                 "set -uo pipefail\n"
                 'here="$(cd "$(dirname "$0")" && pwd)"\n'
                 + "".join(f'bash "$here/{a}/run_all.sh"\n' for a in order))
    t.chmod(0o755)
    print(f"top-up -> {out}: H/He nodes >= {nodes_from}, +{extra} seeds, spots "
          f"{', '.join(f'{x:g}' for x in spots)} cm")
    for a in order:
        print(f"  {a:14s} +{added[a]} runs")
    print(f"  total +{sum(added.values())} runs; start with: bash {t}")
    tf = out / "pilot_times.txt"
    if tf.exists():
        times = {}
        for row in tf.read_text().splitlines():
            parts = row.split()
            if len(parts) == 2:
                times[parts[0]] = float(parts[1])
        smax = max(float(x) for x in probe["spots"])
        hmax = histories(smax, exp)
        per = sum(v for k, v in times.items()
                  if int(re.search(r"_n(\d+)_s", k).group(1)) >= nodes_from)
        cpu = per * sum(histories(x, exp) for x in spots) / hmax \
            * len(probe["anchors"]) * extra
        import os
        nproc = os.cpu_count() or 1
        print(f"  floor arms ~{cpu / 3600:.0f} CPU-h -> ~{cpu / 3600 / nproc:.1f} h wall on "
              f"{nproc} cores (from pilot_times; no-floor arms extra, unmeasured)")
    return added


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# BUILD (floor-lifted thin-wall kernel CANDIDATE)
# --------------------------------------------------------------------------
CANDIDATE = REPO_ROOT / "lunarsim" / "data" / "gcr_thinwall_kernel_perelem_floor_candidate.json"
BUILD_SPOT = 180.0
REL_MAX = 0.30


def _qbar(f: dict, shell: str) -> float:
    r = next(r for r in f["rows"] if r["shell"] == shell)
    return r["doseeq_sv_s"] / r["absorbed_gy_s"] if r["absorbed_gy_s"] > 0 else float("nan")


def build(out: Path, spot: float = BUILD_SPOT, heavies: bool = True,
          rel_max: float = REL_MAX, dest: Path | None = None,
          baseline: Path | None = None, shipped: Path | None = None) -> dict:
    """Write the shipped per-element kernel with the measured floor lift folded in at
    every probed anchor (H/He node by node from the `spot` arm pair, heavies at He's
    albedo per nucleon unless heavies=False; badly measured node lifts regularised).
    Anchors the probe did not cover (50 g/cm2, beyond the 19 g/cm2 gate) are left
    exactly as shipped. Writes a CANDIDATE file only; the shipped kernel is read.

    The lift multiplies the material's NO-FLOOR (pre-floor) kernel. Anchors the probe
    did not cover are copied from the material's current shipped kernel: for poly/EVA
    that keeps the bare 0 g/cm2 point's Al-measured lift (exact there: no wall) and
    poly's untouched 50."""
    import datetime
    from lunarsim import dosimetry as D
    res = collect(out)
    probe = res["probe"]
    use_material(probe.get("material", "aluminium"))
    prof = PROFILES[MATERIAL]
    dest = Path(dest or prof["candidate"])
    baseline = Path(baseline or probe.get("baseline") or prof["baseline"])
    shipped = Path(shipped or prof["shipped"])
    if spot not in res["floor"] or spot not in res["nofloor"]:
        raise SystemExit(f"spot {spot:g} cm: floor and no-floor arms not both complete "
                         f"({', '.join(res['incomplete']) or 'not in probe'})")
    K = json.loads(baseline.read_text())
    stats: dict = {}
    C = lifted_kernel(K, res["floor"][spot], res["nofloor"][spot], heavies, rel_max, stats)
    lifted = sorted(float(a) for a in res["floor"][spot])
    untouched = sorted(float(p["wall_gcm2"]) for p in K["points"]
                       if float(p["wall_gcm2"]) not in res["floor"][spot])
    sp = _untouched_source(K, shipped)
    for p in C["points"]:
        w = float(p["wall_gcm2"])
        if w in untouched:
            p["species"] = copy.deepcopy(sp[w]["species"])
    mf = json.loads((out / arm_name(True, spot) / "manifest.json").read_text())
    mn = json.loads((out / arm_name(False, spot) / "manifest.json").read_text())
    C["meta"]["floor_lift"] = {
        "status": "CANDIDATE",
        "material": MATERIAL,
        "baseline": baseline.name,
        "untouched_from": (shipped.name if shipped.exists() else
                           f"{baseline.name} (bare 0 from {SHIPPED.name}); no "
                           f"{shipped.name} yet"),
        "source": "paper/kernel_floor_probe.py build",
        "probe_dir": str(out), "spot_cm": spot, "floor_top_below_centre_cm": probe["floor_cm"],
        "regolith": "mare 3-layer (lunar_environment.txt profile)",
        "species_measured": list(SPECIES), "heavies": "He albedo per nucleon x A" if heavies
        else "untouched",
        "anchors_lifted_gcm2": lifted, "anchors_untouched_gcm2": untouched,
        "seeds": {"floor": mf.get("seeds_max", mf["seeds"]),
                  "nofloor": mn.get("seeds_max", mn["seeds"]),
                  "topups": mf.get("topups", [])},
        "regularise_rel_max": rel_max,
        "regularise_method": ("bad organ node -> wT-pooled-over-organs lift at the same "
                              "node; if that is bad too, inverse-variance mean of the good "
                              "pooled nodes"),
        "regularised_nodes": f"{stats.get('replaced', 0)}/{stats.get('nodes', 0)}",
        "tail_rule": "nodes above the top measured node (>6 GeV/n) take its lift",
        "provenance": D.provenance(engine="kernel_floor_probe"),
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "note": ("Regolith albedo lift: R_floor = R_shipped x (floor/no-floor) at the same "
                 "spot and histories. Measured on a finite lit disc, so it errs LOW (cosine "
                 "model: the 180 cm disc carries ~0.84 of an infinite ground; pooled fit "
                 "+12+-3% infinite vs +10% at 180). TARGET-BLIND: no flood or OLTARIS number "
                 "used; CAL untouched."),
    }
    C["meta"]["description"] = ("CANDIDATE floor-lifted " + C["meta"]["description"])
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(C, indent=1))
    print(f"wrote {dest}  (lift from the {spot:g} cm arms; anchors lifted {lifted}, "
          f"untouched {untouched}; regularised {stats.get('replaced', 0)}/"
          f"{stats.get('nodes', 0)} node lifts at rel SEM > {rel_max:g})")
    raw = lifted_kernel(K, res["floor"][spot], res["nofloor"][spot], heavies)
    a, b, r = (fold(X, lifted, 400.0) for X in (K, C, raw))
    print("\nsmoothing check, phi 400 (E / no-floor kernel): unsmoothed lift (= compare "
          "'hi') vs candidate; they should agree within the +- of the compare table")
    for ad in lifted:
        print(f"  {ad:6g} g/cm2: unsmoothed {r[ad]['E'] / a[ad]['E']:.3f}   "
              f"candidate {b[ad]['E'] / a[ad]['E']:.3f}")
    check(dest, shipped, baseline)
    return C


def check(cand: Path | None = None, shipped: Path | None = None,
          baseline: Path | None = None) -> dict:
    """Candidate vs its no-floor baseline (the measured lift): E, skin and Q-bar at the
    anchors (and the 19 g/cm2 gate for Al), at solar min and max; the untouched
    anchors' identity with the shipped kernel; GATE_STEP (Al); and, for poly/EVA, the
    measured lift vs the Al lift transferred into the shipped kernel today."""
    from lunarsim import headline_context as HC
    if cand is None:
        cand = PROFILES[MATERIAL]["candidate"]
    C = json.loads(Path(cand).read_text())
    fl = C["meta"].get("floor_lift", {})
    mat = fl.get("material", "aluminium")
    prof = PROFILES[mat]
    if baseline is None:
        baseline = (Path(prof["baseline"]).with_name(fl["baseline"])
                    if fl.get("baseline") else Path(prof["baseline"]))
    K = json.loads(Path(baseline).read_text())
    shipped = Path(shipped or prof["shipped"])
    S = json.loads(shipped.read_text()) if shipped.exists() else None
    lifted = [float(a) for a in fl.get("anchors_lifted_gcm2", [])]
    top = max(float(p["wall_gcm2"]) for p in K["points"])
    depths = sorted(set(lifted) | ({19.0} if top >= 19.0 else set()))
    out = {}
    for phi in (400.0, 1100.0):
        a, b = fold(K, depths, phi), fold(C, depths, phi)
        out[phi] = (a, b)
        print(f"\n{mat} phi {phi:g} MV   candidate / no-floor kernel (= measured lift)")
        print(f"{'g/cm2':>6} {'ship E':>7} {'cand E':>7} {'E':>6} {'+-':>5} {'skin':>6} "
              f"{'Qskin':>6} {'H':>6} {'He':>6}")
        for ad in depths:
            x, y = a[ad], b[ad]
            print(f"{ad:6g} {x['E']:7.1f} {y['E']:7.1f} {y['E'] / x['E']:6.3f} "
                  f"{y['sem'] / x['E']:5.3f} {y['skin'] / x['skin']:6.3f} "
                  f"{y['Qskin'] / x['Qskin']:6.3f} {y['E_H'] / x['E_H']:6.3f} "
                  f"{y['E_He'] / x['E_He']:6.3f}")
    bad = []
    pk = _untouched_source(K, shipped)
    for p in C["points"]:
        w = float(p["wall_gcm2"])
        if w not in lifted and p["species"] != pk[w]["species"]:
            bad.append(w)
    print(f"\nuntouched anchors identical to {'shipped' if S else 'baseline (bare from Al)'}: " +
          ("yes" if not bad else f"NO, changed at {bad}"))
    if mat == "aluminium" and 19.0 in depths and S is not None:
        g = float(getattr(HC, "GATE_STEP", float("nan")))
        s19 = fold(S, [19.0], 400.0)[19.0]["E"]
        b19 = out[400.0][1][19.0]["E"]
        print(f"E@19 (phi 400): shipped {s19:.1f} -> candidate {b19:.1f}; "
              f"GATE_STEP {g:.3f} -> {g * s19 / b19:.3f} if promoted "
              "(same flood numerator)")
    if mat != "aluminium" and S is None:
        print(f"\nno {shipped.name} yet: nothing to compare the measured lift against "
              "(first kernel for this material).")
    elif mat != "aluminium":
        print(f"\nmeasured ({mat}) vs shipped floor lift, E / no-floor E "
              "(transf. = the lift the GUI carries now)")
        print(f"{'g/cm2':>6} {'phi':>5} {'measured':>9} {'+-':>6} {'transf.':>8} "
              f"{'meas/tr':>8}")
        for phi in (400.0, 1100.0):
            a, b = out[phi]
            t = fold(S, depths, phi)
            for ad in depths:
                print(f"{ad:6g} {phi:5g} {b[ad]['E'] / a[ad]['E']:9.3f} "
                      f"{b[ad]['sem'] / a[ad]['E']:6.3f} {t[ad]['E'] / a[ad]['E']:8.3f} "
                      f"{b[ad]['E'] / t[ad]['E']:8.3f}")
        if mat == "polyethylene" and 20.0 not in _kernel_anchors_of(K):
            print("  note: poly E@19 interpolates lifted 10 and unlifted 50 g/cm2 (no 20 "
                  "anchor), as Al did before its 20 anchor.")
    print("CANDIDATE: shipped kernel, CAL and flood untouched; promotion is the user's call.")
    return out


# --- promotion (user option A, 2026-12-14) -----------------------------------
# promote: shipped Al kernel -> *_prefloor.json backup, candidate -> shipped name.
# transfer: poly / EVA per-element kernels have no floor probe of their own yet, so
# they take the MEASURED Al lift R_floor/R_prefloor node by node (same species,
# organ, quantity), linearly interpolated in wall areal density between the lifted
# Al anchors. Anchors above the top lifted Al anchor stay untouched (as Al's 50).
# The albedo is a property of the ground, so the Al ratio is a reasonable stand-in,
# but a hydrogen-rich wall moderates the albedo neutrons differently: the result is
# stamped INDICATIVE and the GUI shows it amber until probe B measures it.
PREFLOOR = SHIPPED.with_name("gcr_thinwall_kernel_perelem_prefloor.json")
TRANSFER_TARGETS = {
    "polyethylene": SHIPPED.with_name("gcr_thinwall_kernel_perelem_poly.json"),
    "evasuit": SHIPPED.with_name("gcr_thinwall_kernel_perelem_eva.json"),
}
TRANSFER_STATUS = "INDICATIVE: Al-measured floor lift transferred"

# Per-material probe profiles (option B, 2026-12-15). baseline = the no-floor kernel
# the lift multiplies; shipped = what the GUI loads now (Al: lifted; poly/EVA: Al lift
# transferred); candidate = where build writes. Poly/EVA probe the walls they carry
# below the gate (their bare 0 point already has the exact Al-measured lift) at the
# 180 cm spot only, the one Al's lift was built from.
PROFILES = {
    "aluminium": {"anchors": ANCHORS, "spots": SPOTS, "baseline": PREFLOOR,
                  "shipped": SHIPPED, "candidate": CANDIDATE},
    "polyethylene": {
        "anchors": (2.025, 10.0), "spots": (180.0,),
        "baseline": SHIPPED.with_name("gcr_thinwall_kernel_perelem_poly_prefloor.json"),
        "shipped": TRANSFER_TARGETS["polyethylene"],
        "candidate": SHIPPED.with_name("gcr_thinwall_kernel_perelem_poly_floor_candidate.json")},
    "evasuit": {
        "anchors": (0.5, 1.0), "spots": (180.0,),
        "baseline": SHIPPED.with_name("gcr_thinwall_kernel_perelem_eva_prefloor.json"),
        "shipped": TRANSFER_TARGETS["evasuit"],
        "candidate": SHIPPED.with_name("gcr_thinwall_kernel_perelem_eva_floor_candidate.json")},
    # Water (2026-12-20): no shipped kernel yet. The baseline is the VACUUM merge output
    # of kernel_material_perelem.py; promotion installs it as _water_prefloor.json.
    # The 20 g/cm2 water shell reaches R_out 35 cm, so the floor sits at 45 cm (vs 30):
    # a cosine ground disc of the 180 cm lit radius gives 0.953 vs 0.973 of an infinite
    # floor, i.e. ~0.3% on a ~+12% lift.
    "water": {
        "anchors": (2.025, 10.0, 20.0), "spots": (180.0,), "floor_cm": 45.0,
        "baseline": SHIPPED.with_name("gcr_thinwall_kernel_perelem_water_candidate.json"),
        "shipped": SHIPPED.with_name("gcr_thinwall_kernel_perelem_water.json"),
        "candidate": SHIPPED.with_name("gcr_thinwall_kernel_perelem_water_floor_candidate.json")},
}
POLY20_BASELINE = SHIPPED.with_name(
    "gcr_thinwall_kernel_perelem_poly_prefloor_anchor20_candidate.json")


def _kernel_anchors(path: Path) -> list:
    return _kernel_anchors_of(json.loads(Path(path).read_text()))


def _kernel_anchors_of(k: dict) -> list:
    return [float(p["wall_gcm2"]) for p in k["points"]]


def _untouched_source(baseline: dict, shipped: Path) -> dict:
    """{wall: point} the anchors a probe did not lift are copied from: the material's
    shipped kernel, or, for a material with no shipped kernel yet (water), the vacuum
    baseline with its bare 0 point taken from the shipped (floor-lifted) Al kernel:
    with no wall the lift is exactly Al's."""
    shipped = Path(shipped)
    if shipped.exists():
        return {float(p["wall_gcm2"]): p for p in json.loads(shipped.read_text())["points"]}
    out = {float(p["wall_gcm2"]): p for p in baseline["points"]}
    if 0.0 in out:
        al = {float(p["wall_gcm2"]): p for p in json.loads(SHIPPED.read_text())["points"]}
        out[0.0] = al[0.0]
    return out


def promote(cand: Path = CANDIDATE, shipped: Path = SHIPPED,
            backup: Path = PREFLOOR, date: str = "2026-12-14",
            label: str = "user option A", material: str | None = None) -> None:
    """Back up the shipped kernel, then install the candidate under the shipped name.
    For poly / EVA (option B) the shipped kernel carries the TRANSFERRED Al lift and
    the vacuum kernel already sits at <stem>_prefloor.json (the orbit fold needs it),
    so the backup goes to <stem>_transferred.json and the prefloor file is kept."""
    cand, shipped, backup = Path(cand), Path(shipped), Path(backup)
    if shipped.exists() and backup.exists():
        raise SystemExit(f"{backup.name} already exists: promotion already done?")
    if not shipped.exists() and material is None:
        raise SystemExit(f"{shipped.name} not found")
    C = json.loads(cand.read_text())
    fl = C["meta"].get("floor_lift", {})
    if fl.get("status") != "CANDIDATE":
        raise SystemExit(f"{cand.name} is not a floor-lift CANDIDATE")
    if material is not None and fl.get("material", material) != material:
        raise SystemExit(f"{cand.name} was built for {fl.get('material')}, not {material}")
    prefloor = shipped.with_name(shipped.stem + "_prefloor.json")
    base = prefloor.with_name(fl["baseline"]) if fl.get("baseline") else prefloor
    if material is not None and base != prefloor and backup != prefloor:
        # the lift multiplied a new vacuum kernel (water's first kernel, or poly with
        # its 20 anchor spliced in): it becomes the prefloor the orbit fold reads
        if not base.exists():
            raise SystemExit(f"{base.name} (the probe's vacuum baseline) is missing")
        if prefloor.exists():
            pb = prefloor.with_name(prefloor.stem + backup.stem[len(shipped.stem):] + ".json")
            if pb.exists():
                raise SystemExit(f"{pb.name} already exists")
            pb.write_bytes(prefloor.read_bytes())
            print(f"backup {pb.name}")
        prefloor.write_bytes(base.read_bytes())
        base.unlink()
        print(f"installed vacuum baseline {base.name} -> {prefloor.name}")
    if material is not None and backup != prefloor and not prefloor.exists():
        raise SystemExit(f"{prefloor.name} (vacuum kernel for orbit folds) is missing")
    if shipped.exists():
        backup.write_bytes(shipped.read_bytes())
    else:
        backup = None
    C["meta"]["floor_lift"]["status"] = f"PROMOTED {date} ({label})"
    C["meta"]["floor_lift"]["prefloor_backup"] = prefloor.name
    if backup is not None and backup != prefloor:
        C["meta"]["floor_lift"]["replaced_backup"] = backup.name
    d = C["meta"].get("description", "")
    if d.startswith("CANDIDATE "):
        C["meta"]["description"] = d[len("CANDIDATE "):]
    shipped.write_text(json.dumps(C, indent=1) + "\n")
    cand.unlink()
    print(f"backup {backup.name if backup else '(none: first kernel)'}; promoted -> "
          f"{shipped.name}; removed {cand.name}")


def promote_material(material: str = "aluminium", date: str | None = None,
                     backup_suffix: str = "_transferred") -> None:
    """CLI promote. Aluminium keeps the 2026-12-14 option-A paths; poly / EVA install
    their own measured candidate over the transferred kernel (option B)."""
    date = date or __import__("datetime").date.today().isoformat()
    if material == "aluminium":
        promote(date=date)
        return
    prof = PROFILES[material]
    shipped = Path(prof["shipped"])
    promote(prof["candidate"], shipped,
            shipped.with_name(shipped.stem + backup_suffix + ".json"), date,
            "user option B: own floor probe", material)


def _lift_at(wall: float, ratios: dict):
    """Per-node ratio arrays interpolated linearly in wall g/cm2 between Al anchors;
    None above the top lifted anchor (untouched)."""
    ws = sorted(ratios)
    if wall > ws[-1] + 1e-9:
        return None
    if wall <= ws[0]:
        return ratios[ws[0]]
    for lo, hi in zip(ws, ws[1:]):
        if lo - 1e-9 <= wall <= hi + 1e-9:
            t = (wall - lo) / (hi - lo)
            a, b = ratios[lo], ratios[hi]
            return {s: {o: {q: [x + t * (y - x) for x, y in zip(a[s][o][q], b[s][o][q])]
                            for q in a[s][o]} for o in a[s]} for s in a}
    raise AssertionError(wall)


def al_lift_ratios(lifted: dict, prefloor: dict) -> dict:
    """{wall: {species: {organ: {q: [R_floor/R_prefloor per node]}}}} at the lifted
    Al anchors (ratio 1 where the prefloor response is zero)."""
    anchors = [float(a) for a in lifted["meta"]["floor_lift"]["anchors_lifted_gcm2"]]
    pa = {float(p["wall_gcm2"]): p for p in prefloor["points"]}
    out = {}
    for p in lifted["points"]:
        w = float(p["wall_gcm2"])
        if w not in anchors:
            continue
        out[w] = {}
        for s, sp in p["species"].items():
            ref = pa[w]["species"][s]
            out[w][s] = {o: {q: [(x / r) if r else 1.0 for x, r in
                                 zip(sp["R"][o][q], ref["R"][o][q])]
                             for q in sp["R"][o]} for o in sp["R"]}
    return out


def transfer(target: Path, lifted: Path = SHIPPED, prefloor: Path = PREFLOOR,
             date: str = "2026-12-14") -> list:
    """Apply the measured Al floor lift to a poly / EVA per-element kernel in place
    (backup *_prefloor.json first). Returns the anchors lifted."""
    target = Path(target)
    T = json.loads(target.read_text())
    if "floor_lift" in T["meta"]:
        raise SystemExit(f"{target.name} already carries a floor lift")
    L, P = json.loads(Path(lifted).read_text()), json.loads(Path(prefloor).read_text())
    if not str(L["meta"].get("floor_lift", {}).get("status", "")).startswith("PROMOTED"):
        raise SystemExit("Al floor lift is not promoted yet")
    ratios = al_lift_ratios(L, P)
    backup = target.with_name(target.stem + "_prefloor.json")
    if backup.exists():
        raise SystemExit(f"{backup.name} already exists")
    backup.write_bytes(target.read_bytes())
    done, kept = [], []
    for p in T["points"]:
        w = float(p["wall_gcm2"])
        r = _lift_at(w, ratios)
        if r is None:
            kept.append(w)
            continue
        for s, sp in p["species"].items():
            if sp["nodes_pernuc_mev"] != L["points"][0]["species"][s]["nodes_pernuc_mev"]:
                raise SystemExit(f"node grid mismatch for {s}")
            for o in sp["R"]:
                for q in sp["R"][o]:
                    f = r[s][o][q]
                    sp["R"][o][q] = [x * k for x, k in zip(sp["R"][o][q], f)]
                    if "Rsem" in sp and o in sp["Rsem"] and q in sp["Rsem"][o]:
                        sp["Rsem"][o][q] = [x * k for x, k in zip(sp["Rsem"][o][q], f)]
        done.append(w)
    fl = L["meta"]["floor_lift"]
    T["meta"]["floor_lift"] = {
        "status": TRANSFER_STATUS,
        "date": date,
        "method": "R x (Al R_floor / Al R_prefloor) per species/organ/quantity/node, "
                  "linear in wall g/cm2 between the lifted Al anchors",
        "al_anchors_gcm2": sorted(ratios),
        "anchors_lifted_gcm2": sorted(done),
        "anchors_untouched_gcm2": sorted(kept),
        "al_source": Path(lifted).name, "al_prefloor": Path(prefloor).name,
        "al_provenance": fl.get("provenance"),
        "prefloor_backup": backup.name,
        "note": "No floor probe for this material yet (probe B pending). The ground "
                "albedo is a property of the regolith, but a hydrogen-rich wall "
                "moderates the albedo neutrons differently from Al: indicative.",
    }
    target.write_text(json.dumps(T, indent=1) + "\n")
    print(f"{target.name}: lifted {sorted(done)}, untouched {sorted(kept)}; "
          f"backup {backup.name}")
    return done


def transfer_check(material: str, target: Path | None = None) -> None:
    """E with transferred lift / prefloor E at the material's anchors and 19 g/cm2."""
    target = Path(target or TRANSFER_TARGETS[material])
    T = json.loads(target.read_text())
    B = json.loads(target.with_name(target.stem + "_prefloor.json").read_text())
    depths = sorted({float(p["wall_gcm2"]) for p in T["points"]})
    for phi in (400.0, 1100.0):
        a, b = fold(B, depths, phi), fold(T, depths, phi)
        print(f"\n{material} phi {phi:g} MV  E prefloor -> lifted (ratio)")
        for d in depths:
            print(f"  {d:6g}  {a[d]['E']:7.1f} -> {b[d]['E']:7.1f}  ({b[d]['E'] / a[d]['E']:.3f})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("emit")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--material", default="aluminium", choices=sorted(PROFILES))
    pe.add_argument("--anchors", type=float, nargs="+", default=None,
                    help="default: the material's profile")
    pe.add_argument("--spots", type=float, nargs="+", default=None,
                    help="default: the material's profile")
    pe.add_argument("--seeds", type=int, default=SEEDS)
    pe.add_argument("--floor-cm", type=float, default=None,
                    help=f"floor top below phantom centre (default: profile, else {FLOOR_CM:g})")
    pe.add_argument("--baseline", type=Path, default=None,
                    help="no-floor kernel the lift multiplies (default: the profile's)")
    pe.add_argument("--hist-exp", type=float, default=HIST_EXP)
    pe.add_argument("--threads", type=int, default=1)
    ps = sub.add_parser("estimate")
    ps.add_argument("out", type=Path)
    ps.add_argument("--nproc", type=int, default=None)
    pt = sub.add_parser("topup")
    pt.add_argument("out", type=Path)
    pt.add_argument("--spots", type=float, nargs="+", default=None,
                    help="default: the probe's spots among 90/180 cm")
    pt.add_argument("--nodes-from", type=int, default=TOPUP_NODES_FROM)
    pt.add_argument("--extra", type=int, default=TOPUP_EXTRA)
    pt.add_argument("--threads", type=int, default=1)
    pb = sub.add_parser("build")
    pb.add_argument("out", type=Path)
    pb.add_argument("--spot", type=float, default=BUILD_SPOT)
    pb.add_argument("--no-heavies", action="store_true")
    pb.add_argument("--rel-max", type=float, default=REL_MAX)
    pb.add_argument("--dest", type=Path, default=None,
                    help="default: the material's candidate path")
    pb.add_argument("--baseline", type=Path, default=None,
                    help="no-floor kernel to lift, instead of the one recorded at emit "
                         "(e.g. a vacuum kernel re-merged with more seeds)")
    pk = sub.add_parser("check")
    pk.add_argument("--cand", type=Path, default=None)
    pk.add_argument("--material", default="aluminium", choices=sorted(PROFILES),
                    help="whose candidate to check when --cand is not given")
    pc = sub.add_parser("compare")
    pc.add_argument("out", type=Path)
    pc.add_argument("--phi", type=float, default=400.0)
    pp = sub.add_parser("promote")
    pp.add_argument("--material", default="aluminium", choices=sorted(PROFILES))
    pp.add_argument("--date", default=None, help="promotion date stamp (default today)")
    pp.add_argument("--backup-suffix", default="_transferred",
                    help="shipped kernel backup <stem><suffix>.json (and the old prefloor's, "
                         "when a new vacuum baseline is installed)")
    px = sub.add_parser("transfer")
    px.add_argument("materials", nargs="*", default=list(TRANSFER_TARGETS))
    px.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "emit":
        emit(a.out, a.anchors, a.spots, a.seeds, a.floor_cm, a.hist_exp, a.threads,
             a.material, a.baseline)
    elif a.cmd == "estimate":
        estimate(a.out, a.nproc)
    elif a.cmd == "build":
        build(a.out, a.spot, not a.no_heavies, a.rel_max, a.dest,
              baseline=a.baseline)
    elif a.cmd == "check":
        check(a.cand or PROFILES[a.material]["candidate"])
    elif a.cmd == "topup":
        topup(a.out, a.spots, a.nodes_from, a.extra, a.threads)
    elif a.cmd == "promote":
        promote_material(a.material, a.date, a.backup_suffix)
    elif a.cmd == "transfer":
        for m in a.materials:
            if not a.check_only:
                transfer(TRANSFER_TARGETS[m])
            transfer_check(m)
    else:
        compare(a.out, a.phi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
