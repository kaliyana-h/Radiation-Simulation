#!/usr/bin/env bash
# Extend the polyethylene SPE depth kernel above 75 g/cm2 (2026-12-09).
#
# Why. The shipped poly kernel (lunarsim/data/spe_proton_kernel_depth_poly.json)
# stops at 75 g/cm2, where the old 200 cm source sphere ran out of room. Thicker
# poly walls fold on the Al kernel (amber), so the Feb-1956 dome BFO steps
# 13.4 -> 17.9 mGy-Eq (+33%) between 75 and 76 g/cm2. This measures 100/150/200
# g/cm2 (the Al grid's deep end) through real polyethylene, with the same recipe
# as every poly depth: 31 base nodes + CSDA threshold nodes, 8 seeds, same phantom,
# scorers, spot margin and hist0.
#
# Geometry. Walls that no longer fit get a larger source stand-off
# (spe_depth_kernel.beam_radius_cm: 250/600/950 cm, world half-width +50 cm). The
# discs fire parallel beams through vacuum, so the stand-off does not change what
# reaches the shell; spot and histories follow the same rule as every depth
# (165/240/310 cm spot, 450/952/1588 histories per beam). Every existing run's
# parameter file is byte-identical (checked by the unit tests).
#
# Cost. Histories scale with spot area, so the three depths together are ~5.8x the
# original poly base batch in histories (100 alone ~0.9x, 150 ~1.9x, 200 ~3.1x).
# Stage it if needed: EXT_DEPTHS="100" first, then EXT_DEPTHS="100 150 200" (always
# pass the cumulative list: the candidate is rebuilt from the shipped kernel each
# invocation, and finished batches are skipped via their .done marker).
#
# Per depth (each batch resumable):
#   1. adddepths --extend: base + threshold nodes at that depth;
#   2. up to $PASSES top-up passes at that depth (the node-thinning check, target-blind);
#   3. variance-targeted Aug-1972 reseed (8 more seeds on the nodes carrying half the
#      fold's MC variance), as the 35/50/75 poly depths had;
# then a report on the candidate. Nothing is promoted: the candidate is
# lunarsim/data/spe_proton_kernel_depth_poly_ext_candidate.json.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_poly_extend.sh 2>&1 | tee runs/spe_poly_ext.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

EXT_DEPTHS=${EXT_DEPTHS:-"100 150 200"}
PASSES=${PASSES:-2}
PY=.venv/bin/python
K=( "$PY" paper/spe_depth_kernel.py --material polyethylene )
SHIPPED=lunarsim/data/spe_proton_kernel_depth_poly.json
CAND=lunarsim/data/spe_proton_kernel_depth_poly_ext_candidate.json
REPORT=paper/spe_depth_kernel_report_poly_ext.txt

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
    B=runs/spe_poly_ext_w${d}
    [ -f "$B/manifest.json" ] || "${K[@]}" adddepths --extend --base "$CAND" \
        --out "$B" --depths "$d"
    run_batch "$B"
    "${K[@]}" merge --base "$CAND" --out "$B" --dest "$CAND"

    for pass in $(seq 1 "$PASSES"); do
        T=runs/spe_poly_ext_w${d}_topup${pass}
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

    RS=runs/spe_poly_ext_w${d}_reseed
    [ -f "$RS/manifest.json" ] || "${K[@]}" topup --base "$CAND" --out "$RS" \
        --depths "$d" --reseed-depths "$d" --reseed-var-frac 0.5 \
        --reseed-seeds 8 --reseed-events aug1972
    run_batch "$RS"
    "${K[@]}" merge --base "$CAND" --out "$RS" --dest "$CAND"
done

"${K[@]}" report --kernel "$CAND" --walls 50 75 100 150 200 > "$REPORT"
echo "candidate kernel: $CAND"
echo "report:           $REPORT"
echo "push both (git add -f if data/ ignores it) for the laptop review."
