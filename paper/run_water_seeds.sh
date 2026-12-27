#!/usr/bin/env bash
# More seeds for the water GCR kernel at 10 and 20 g/cm2 (4 -> 16, base and tail).
#
# Why. Those two anchors carry the water kernel's largest Monte Carlo error; 16 seeds
# should roughly halve it. OPTIONAL: no shipped number is known to be wrong.
#
# How. The finished 4-seed runs in runs/perelem_water are COPIED to
# runs/perelem_water_s16, so only seeds 5-16 run (1968 TOPAS jobs; all 2624 if the old
# batch is gone). The two anchors are spliced into the no-floor kernel, then the
# regolith lift already measured in runs/kernel_floor_water is applied again.
# Resumable: re-run the same command after a crash.
#
# Writes CANDIDATES only; the shipped kernel is read, never written.
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_water_seeds.sh 2>&1 | tee runs/water_seeds.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-16}
OLD=runs/perelem_water
OUT=runs/perelem_water_s$SEEDS
FLOOR=runs/kernel_floor_water
DATA=lunarsim/data
PRE=$DATA/gcr_thinwall_kernel_perelem_water_prefloor.json
VAC=$DATA/gcr_thinwall_kernel_perelem_water_prefloor_anchor10_20_candidate.json
CAND=$DATA/gcr_thinwall_kernel_perelem_water_floor_candidate.json
REPORT=paper/kernel_water_seeds_report.txt
SEL=(--material water --walls 10 20 --seeds "$SEEDS")

# Checked before the long batch, not after it.
[ -f "$FLOOR/probe.json" ] || { echo "$FLOOR is missing: the regolith lift could not be re-applied"; exit 1; }
[ -f "$PRE" ] || { echo "$PRE is missing"; exit 1; }

if [ ! -f "$OUT/run_all.sh" ]; then
    mkdir -p "$OUT"
    for d in w10_base w10_tail w20_base w20_tail; do
        if [ -d "$OLD/$d" ]; then cp -r "$OLD/$d" "$OUT/"
        else echo "$OLD/$d not found: all of its seeds will be run"; fi
    done
    "$PY" paper/kernel_material_perelem.py emit "${SEL[@]}" --out "$OUT"
fi
bash "$OUT/run_all.sh"

"$PY" paper/kernel_material_perelem.py merge "${SEL[@]}" --out "$OUT" --into "$PRE" --dest "$VAC"
"$PY" paper/kernel_floor_probe.py build "$FLOOR" --baseline "$VAC" --dest "$CAND" | tee "$REPORT"
echo "push these three for the laptop review (git add -f if needed); do not promote yet:"
printf '  %s\n' "$VAC" "$CAND" "$REPORT"
