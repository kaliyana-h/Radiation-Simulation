#!/usr/bin/env bash
# SPE depth kernel, top-up pass 4 (OPTIONAL): Aug-1972 behind deep walls.
#
# Why. After pass 3 (shipped, a50916d) Oct-1989 is clean, but the kernel report
# still flags Aug-1972 at depth (sky 1.0 report, paper/spe_depth_kernel_report.txt):
#   BFO MC rel 8.6 / 4.7 / 6.5 / 7.2 / 7.9 %  at 50 / 75 / 100 / 150 / 200 g/cm2
#   log-log thinning +12 / +11 / -8 / -5 %     at 50 / 100 / 150 / 200 g/cm2
# Aug is never the worst event at depth (Feb-1956 is), so this does not move the
# GUI design-event headline; it tightens the Aug numbers and clears the flags.
# This pass
#   * refines the node intervals the thinning check still flags (6 new nodes each
#     at 150 and 200 g/cm2, ~0.9-1.6 GeV);
#   * re-seeds (+24 seeds on the base 8) the nodes carrying 80% of the Aug fold
#     variance at 50-200 g/cm2 (--reseed-var-frac, Aug only).
# Planned from the committed kernel JSON, so the plan matches the laptop dry-run:
# 1752 runs (pass 3 was 2424).
#
# The merged kernel goes to a CANDIDATE file; the shipped kernel is not touched.
# Target-blind: run selection uses only the kernel's own MC noise.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_topup4.sh 2>&1 | tee runs/spe_depth_topup4.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PY=.venv/bin/python
OUT=runs/spe_depth_topup4
CAND=lunarsim/data/spe_proton_kernel_depth_pass4.json
REPORT=paper/spe_depth_kernel_report_pass4.txt
DEEP=(50 75 100 150 200)

if [ -f "$OUT/manifest.json" ]; then
    echo "reusing existing batch $OUT (delete it to re-plan)"
else
    "$PY" paper/spe_depth_kernel.py topup --out "$OUT" \
        --depths "${DEEP[@]}" --reseed-depths "${DEEP[@]}" \
        --reseed-var-frac 0.8 --reseed-events aug1972 --reseed-seeds 24
fi

bash "$OUT/run_all.sh"

# merge refuses (SystemExit) if any run left no output; re-run run_all.sh then.
"$PY" paper/spe_depth_kernel.py merge --out "$OUT" --dest "$CAND"
"$PY" paper/spe_depth_kernel.py report --kernel "$CAND" > "$REPORT"
echo "candidate kernel: $CAND"
echo "report:           $REPORT"
echo "push both (git add -f if data/ ignores it) for the laptop comparison."
