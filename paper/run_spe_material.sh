#!/usr/bin/env bash
# Per-material SPE proton depth kernel: polyethylene, water or EVA suit laminate.
#
# Why. The shipped SPE depth kernel (lunarsim/data/spe_proton_kernel_depth.json) is
# transported through an Al shell. Polyethylene walls and the EVA suit fold on it
# flagged amber ("indicative"). This builds the same kernel through the real wall
# material, so those designs get a calibrated SPE number (same role as the
# per-element poly/EVA GCR kernels promoted 2026-11-30).
#
# Same geometry, phantom, scorers (D/I/N), 31-node base grid and 8 seeds as the Al
# kernel. Depth grids: evasuit 0-2 g/cm2 (suit ~0.28), polyethylene 0-75 g/cm2
# (75 is the geometry cap: R_out 94.8 cm, spot 130 cm), water 0-75 g/cm2 with
# 0.5/1 in the base grid (added 2026-12-20). Thicker walls keep folding on the Al
# kernel (amber) until an extend batch (see run_spe_poly_extend.sh) is run.
#
# Steps (each batch is skipped if its .done marker exists, so a re-run resumes):
#   1. base batch (31 nodes x depths x 8 seeds) + threshold batch (CSDA-placed
#      nodes around each depth's range threshold), emitted together;
#   2. collect base -> candidate JSON, merge threshold batch into it;
#   2b. polyethylene only: extra depths 0.5, 1 g/cm2 inside the grid (adddepths:
#      base + threshold nodes), so the 0-2 g/cm2 interval is measured, not
#      interpolated (added 2026-12-02);
#   3. up to $PASSES automatic top-up passes (the Al kernel's own node-thinning
#      check, target-blind), stopping early when the plan is empty;
#   3b. polyethylene and water: variance-targeted Aug-1972 reseed at 35/50/75 g/cm2
#      (8 more seeds on the nodes carrying half the fold's MC variance; seeds
#      numbered after the kernel's own, so they pool as independent samples);
#   4. report (includes material/Al ratios at equal g/cm2; bare point must be ~1).
#
# Output is a CANDIDATE (..._candidate.json); promote with git mv once reviewed.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_material.sh evasuit 2>&1 | tee runs/spe_eva.log
#   bash paper/run_spe_material.sh polyethylene 2>&1 | tee runs/spe_poly.log
#   bash paper/run_spe_material.sh water 2>&1 | tee runs/spe_water.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

MAT=${1:?usage: run_spe_material.sh evasuit|polyethylene|water}
case "$MAT" in
    evasuit) TAG=eva ;;
    polyethylene) TAG=poly ;;
    water) TAG=water ;;
    *) echo "material must be evasuit, polyethylene or water" >&2; exit 2 ;;
esac
PASSES=${PASSES:-2}
PY=.venv/bin/python
K=( "$PY" paper/spe_depth_kernel.py --material "$MAT" )
BASE=runs/spe_${TAG}
THR=runs/spe_${TAG}_thresh
CAND=lunarsim/data/spe_proton_kernel_depth_${TAG}_candidate.json
REPORT=paper/spe_depth_kernel_report_${TAG}.txt

run_batch() {   # $1 = batch dir; skip if already finished
    if [ -f "$1/.done" ]; then
        echo "batch $1 already done"
    else
        bash "$1/run_all.sh"
        touch "$1/.done"
    fi
}

[ -f "$BASE/manifest.json" ] || "${K[@]}" emit --out "$BASE"
[ -f "$THR/manifest.json" ] || "${K[@]}" threshold --out "$THR"
run_batch "$BASE"
run_batch "$THR"

# Rebuilt from scratch on every invocation, so re-running never double-merges.
# collect/merge refuse (SystemExit) if any run left no output: delete that
# batch's .done and re-run this script.
"${K[@]}" collect --out "$BASE" --dest "$CAND"
"${K[@]}" merge --base "$CAND" --out "$THR" --dest "$CAND"

if [ "$MAT" = polyethylene ]; then
    ADD=runs/spe_${TAG}_adddepths
    [ -f "$ADD/manifest.json" ] || "${K[@]}" adddepths --base "$CAND" --out "$ADD"
    run_batch "$ADD"
    "${K[@]}" merge --base "$CAND" --out "$ADD" --dest "$CAND"
fi

for pass in $(seq 1 "$PASSES"); do
    T=runs/spe_${TAG}_topup${pass}
    if [ ! -f "$T/manifest.json" ]; then
        total=$("${K[@]}" topup --base "$CAND" --dry-run | awk '/total/ {print $2}')
        echo "top-up pass $pass: ${total:-0} runs planned"
        if [ "${total:-0}" = 0 ]; then break; fi
        "${K[@]}" topup --base "$CAND" --out "$T"
    fi
    run_batch "$T"
    "${K[@]}" merge --base "$CAND" --out "$T" --dest "$CAND"
done

if [ "$MAT" = polyethylene ] || [ "$MAT" = water ]; then
    RS=runs/spe_${TAG}_reseed
    [ -f "$RS/manifest.json" ] || "${K[@]}" topup --base "$CAND" --out "$RS" \
        --depths 35 50 75 --reseed-depths 35 50 75 --reseed-var-frac 0.5 \
        --reseed-seeds 8 --reseed-events aug1972
    run_batch "$RS"
    "${K[@]}" merge --base "$CAND" --out "$RS" --dest "$CAND"
fi

"${K[@]}" report --kernel "$CAND" > "$REPORT"
echo "candidate kernel: $CAND"
echo "report:           $REPORT"
echo "push both (git add -f if data/ ignores it) for the laptop review."
