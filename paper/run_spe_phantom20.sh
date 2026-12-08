#!/usr/bin/env bash
# SPE proton depth kernel in a 20 cm water phantom (ICRP-organ-depth candidate).
#
# Why. The production SPE kernel scores organs in a 15 cm water sphere. Its
# wT-weighted mean organ shielding is ~13 g/cm2 vs ~15.3 for the ICRP-110 adult
# phantoms (Matthiae, Berger & Reitz 2013, Table 1), so the organ-weighted SPE dose
# reads high on thin walls (advisory caveat, headline_context.ORGAN_DEPTH_SPE). This
# rebuilds the same kernel in a 20 cm sphere, which spans mean shielding 10-20 g/cm2,
# and places each ICRP-103 organ in the shell whose mean shielding matches its
# ICRP-110 value (printed by `phantom-info`). Shells skin 0-0.5, mid 3-6 (BFO) and
# deep 6-11 cm keep the production DEPTHS, so the depth-defined headlines are
# comparable. Nothing is fitted to a target. Output is a CANDIDATE only.
#
# Same wall material (aluminium), scorers (D/I/N), 31-node base grid, 8 seeds,
# depths 0-200 g/cm2 and adddepths 0.5/1 as the shipped Al kernel. The larger
# phantom widens the beam spot (30 cm at thin walls vs 25), so histories rise ~1.4x.
#
# Steps (each batch is skipped if its .done marker exists, so a re-run resumes):
#   0. phantom-info (shells, organ placement, run counts);
#   1. base batch + threshold batch;
#   2. collect -> candidate JSON, merge threshold batch;
#   2b. adddepths 0.5, 1 g/cm2;
#   3. up to $PASSES automatic top-up passes (stops early when the plan is empty);
#   4. report, then compare vs the shipped r15 kernel (E ratio vs the advisory
#      reweight prediction; skin D and BFO should sit near 1).
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_phantom20.sh 2>&1 | tee runs/spe_p20.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PASSES=${PASSES:-2}
PY=.venv/bin/python
K=( "$PY" paper/spe_depth_kernel.py --material aluminium --phantom r20 )
BASE=runs/spe_p20
THR=runs/spe_p20_thresh
ADD=runs/spe_p20_adddepths
CAND=lunarsim/data/spe_proton_kernel_depth_p20_candidate.json
SHIPPED=lunarsim/data/spe_proton_kernel_depth.json
REPORT=paper/spe_depth_kernel_report_p20.txt
COMPARE=paper/spe_phantom20_compare.txt

run_batch() {   # $1 = batch dir; skip if already finished
    if [ -f "$1/.done" ]; then
        echo "batch $1 already done"
    else
        bash "$1/run_all.sh"
        touch "$1/.done"
    fi
}

"${K[@]}" phantom-info
[ -f "$BASE/manifest.json" ] || "${K[@]}" emit --out "$BASE"
[ -f "$THR/manifest.json" ] || "${K[@]}" threshold --out "$THR"
run_batch "$BASE"
run_batch "$THR"

# Rebuilt from scratch on every invocation, so re-running never double-merges.
"${K[@]}" collect --out "$BASE" --dest "$CAND"
"${K[@]}" merge --base "$CAND" --out "$THR" --dest "$CAND"

[ -f "$ADD/manifest.json" ] || "${K[@]}" adddepths --base "$CAND" --out "$ADD" --depths 0.5 1
run_batch "$ADD"
"${K[@]}" merge --base "$CAND" --out "$ADD" --dest "$CAND"

for pass in $(seq 1 "$PASSES"); do
    T=runs/spe_p20_topup${pass}
    if [ ! -f "$T/manifest.json" ]; then
        total=$("${K[@]}" topup --base "$CAND" --dry-run | awk '/total/ {print $2}')
        echo "top-up pass $pass: ${total:-0} runs planned"
        if [ "${total:-0}" = 0 ]; then break; fi
        "${K[@]}" topup --base "$CAND" --out "$T"
    fi
    run_batch "$T"
    "${K[@]}" merge --base "$CAND" --out "$T" --dest "$CAND"
done

"${K[@]}" report --kernel "$CAND" > "$REPORT"
"${K[@]}" compare --kernel "$CAND" --base "$SHIPPED" | tee "$COMPARE"
echo "candidate kernel: $CAND"
echo "report:           $REPORT"
echo "comparison:       $COMPARE"
echo "push all three (git add -f if data/ ignores it) for the laptop review."
