#!/usr/bin/env bash
# Extend a material SPE depth kernel above its measured grid (generalised from
# paper/run_spe_poly_extend.sh, which is kept as the record of the 2026-12-09 poly run).
#
# Why. A material kernel stops at its grid top (water and poly were 75 g/cm2). Thicker
# walls of that material fold on the Al kernel, so the dose steps up at the grid top
# (poly Feb-1956 dome BFO +33% between 75 and 76 g/cm2; water reads 0.44-0.74x Al for
# BFO dose equivalent at 75). This measures the material's "extend_depths" (100/150/200
# g/cm2 = the Al grid's deep end) through the real material, with the same recipe as
# every depth: 31 base nodes + CSDA threshold nodes, 8 seeds, same phantom, scorers,
# spot margin and hist0. Walls beyond the 200 cm source sphere get a larger stand-off
# (spe_depth_kernel.beam_radius_cm); the discs fire parallel beams through vacuum, so
# the stand-off does not change what reaches the shell.
#
# Water dry run (2026-12-26): 100 g/cm2 296 runs (spot 160 cm, 423 hist/beam), 150 296
# runs (225 cm, 837), 200 280 runs (295 cm, 1438) = 872 base runs, histories dominated
# by 200 g/cm2 (~5.8x a base batch for poly, similar here). Stage it if needed:
# EXT_DEPTHS="100" first, then EXT_DEPTHS="100 150 200" (always the cumulative list: the
# candidate is rebuilt from the shipped kernel each invocation; finished batches are
# skipped via their .done marker).
#
# Per depth (each batch resumable):
#   1. adddepths --extend: base + threshold nodes at that depth;
#   2. up to $PASSES top-up passes (the node-thinning check, target-blind);
#   3. variance-targeted Aug-1972 reseed (8 more seeds on the nodes carrying half the
#      fold's MC variance);
# then a report on the candidate. Nothing is promoted: the candidate is
# lunarsim/data/spe_proton_kernel_depth_<tag>_ext_candidate.json.
#
# Needs the SHIPPED kernel for that material (promote the base kernel first).
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   MATERIAL=water bash paper/run_spe_extend.sh 2>&1 | tee runs/spe_water_ext.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"
: "${MATERIAL:?set MATERIAL=water (or polyethylene)}"

case "$MATERIAL" in
    water)        TAG=water ;;
    polyethylene) TAG=poly ;;
    *) echo "no extension set up for MATERIAL=$MATERIAL" >&2; exit 1 ;;
esac

EXT_DEPTHS=${EXT_DEPTHS:-"100 150 200"}
PASSES=${PASSES:-2}
PY=.venv/bin/python
K=( "$PY" paper/spe_depth_kernel.py --material "$MATERIAL" )
SHIPPED=lunarsim/data/spe_proton_kernel_depth_${TAG}.json
CAND=lunarsim/data/spe_proton_kernel_depth_${TAG}_ext_candidate.json
REPORT=paper/spe_depth_kernel_report_${TAG}_ext.txt

[ -f "$SHIPPED" ] || { echo "missing $SHIPPED: promote the base kernel first" >&2; exit 1; }

run_batch() {   # $1 = batch dir; skip if already finished
    if [ -f "$1/.done" ]; then
        echo "batch $1 already done"
    else
        bash "$1/run_all.sh"
        touch "$1/.done"
    fi
}

# Rebuilt from the shipped kernel on every invocation, so re-running never
# double-merges. merge refuses (SystemExit) if any run left no output: delete that
# batch's .done and re-run this script.
cp "$SHIPPED" "$CAND"

for d in $EXT_DEPTHS; do
    B=runs/spe_${TAG}_ext_w${d}
    [ -f "$B/manifest.json" ] || "${K[@]}" adddepths --extend --base "$CAND" \
        --out "$B" --depths "$d"
    run_batch "$B"
    "${K[@]}" merge --base "$CAND" --out "$B" --dest "$CAND"

    for pass in $(seq 1 "$PASSES"); do
        T=runs/spe_${TAG}_ext_w${d}_topup${pass}
        if [ ! -f "$T/manifest.json" ]; then
            total=$("${K[@]}" topup --base "$CAND" --depths "$d" --dry-run \
                    | awk '/total/ {print $2}')
            echo "w${d} top-up pass $pass: ${total:-0} runs planned"
            if [ "${total:-0}" = 0 ]; then break; fi
            "${K[@]}" topup --base "$CAND" --depths "$d" --out "$T"
        fi
        run_batch "$T"
        "${K[@]}" merge --base "$CAND" --out "$T" --dest "$CAND"
    done

    RS=runs/spe_${TAG}_ext_w${d}_reseed
    [ -f "$RS/manifest.json" ] || "${K[@]}" topup --base "$CAND" --out "$RS" \
        --depths "$d" --reseed-depths "$d" --reseed-var-frac 0.5 \
        --reseed-seeds 8 --reseed-events aug1972
    run_batch "$RS"
    "${K[@]}" merge --base "$CAND" --out "$RS" --dest "$CAND"
done

"${K[@]}" report --kernel "$CAND" --walls 50 75 100 150 200 > "$REPORT"
echo "candidate kernel: $CAND"
echo "report:           $REPORT"
echo "push both (git add -f if data/ ignores it) for the laptop review; do not promote yet."
