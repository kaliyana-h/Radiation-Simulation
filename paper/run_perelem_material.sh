#!/usr/bin/env bash
# Per-element (10-ion) thin-wall GCR kernels through polyethylene, water and the EVA laminate.
#
# Why. Under the per-element default every polyethylene / suit wall folds on the
# ALUMINIUM per-element kernel (GUI amber "indicative"). This builds the same recipe
# (10 ions, base + 20 GeV/n tail nodes, shell wall, phantom skin) through the real
# material. Spots cover the shell outer radius (poly 10 -> 35 cm, poly 50 -> 92 cm,
# histories scaled by (spot/22)^2); the bare anchor is copied from the Al kernel.
#   evasuit       656 runs  (0.06x the Al 45 cm 50-anchor batch)
#   polyethylene 1808 runs  (2.1x; the poly 50 anchor at 70 histories is ~93% of it)
#   water        2136 runs  (2.08x; anchors 2.025/10/20/50, added 2026-12-20)
# The script is resumable: re-running it skips finished runs and re-uses the batch.
#
# Output is a CANDIDATE (lunarsim/data/gcr_thinwall_kernel_perelem_*_candidate.json),
# which dosimetry ignores. Target-blind: validate compares the candidate with the Al
# per-element kernel at the same areal density (tool vs itself). No CAL change.
#
# Run on the PC, inside tmux (EVA first: small, gives an early read):
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_perelem_material.sh evasuit 2>&1 | tee runs/perelem_eva.log
#   bash paper/run_perelem_material.sh polyethylene 2>&1 | tee runs/perelem_poly.log
#   bash paper/run_perelem_material.sh water 2>&1 | tee runs/perelem_water.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

MAT=${1:?usage: run_perelem_material.sh evasuit|polyethylene|water}
case "$MAT" in
    evasuit) TAG=eva ;;
    polyethylene) TAG=poly ;;
    water) TAG=water ;;
    *) echo "unknown material $MAT"; exit 2 ;;
esac
PY=.venv/bin/python
H=paper/kernel_material_perelem.py
OUT=runs/perelem_$TAG
REPORT=paper/kernel_perelem_${TAG}_report.txt

"$PY" "$H" plan --material "$MAT"
if [ -f "$OUT/run_all.sh" ]; then
    echo "reusing existing batch $OUT (delete it to re-plan)"
else
    "$PY" "$H" emit --material "$MAT" --out "$OUT"
fi

bash "$OUT/run_all.sh"

# merge refuses (SystemExit) if any run left no output; re-run this script then.
"$PY" "$H" merge --material "$MAT" --out "$OUT"
"$PY" "$H" validate --material "$MAT" | tee "$REPORT" || true
echo "candidate: lunarsim/data/gcr_thinwall_kernel_perelem_${TAG}_candidate.json"
echo "report:    $REPORT"
echo "push both (git add -f if needed) for the laptop review; do not promote yet."
