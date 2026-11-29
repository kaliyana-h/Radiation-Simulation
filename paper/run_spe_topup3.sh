#!/usr/bin/env bash
# SPE depth kernel, top-up pass 3: Oct-1989 / Aug-1972 behind deep walls.
#
# Why. Under the shipped K2021 spectra the kernel report flags
#   oct1989 150/200 g/cm2  log-log thinning -6% (steady sign)
#   aug1972 50-200 g/cm2   BFO MC rel 6-14%, one node up to 21% of the dose
# Most of that noise sits in a few sub-penetrating nodes (~100-300 MeV, plus the
# 15/30 MeV nodes for Aug at 50-75 g/cm2). This pass
#   * refines the node intervals the thinning check still flags at 50-200 g/cm2;
#   * re-seeds (+24 seeds on the base 8) the measured nodes carrying 80% of the
#     Aug/Oct fold variance at each of those depths (--reseed-var-frac).
# Planned from the committed kernel JSON, so the plan is identical to the laptop
# dry-run: 2424 runs (about the size of top-up pass 1, 2352 runs).
#
# The merged kernel goes to a CANDIDATE file; the shipped kernel is not touched.
# Target-blind: run selection uses only the kernel's own MC noise.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_topup3.sh 2>&1 | tee runs/spe_depth_topup3.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PY=.venv/bin/python
OUT=runs/spe_depth_topup3
CAND=lunarsim/data/spe_proton_kernel_depth_pass3.json
REPORT=paper/spe_depth_kernel_report_pass3.txt
DEEP=(50 75 100 150 200)

if [ -f "$OUT/manifest.json" ]; then
    echo "reusing existing batch $OUT (delete it to re-plan)"
else
    "$PY" paper/spe_depth_kernel.py topup --out "$OUT" \
        --depths "${DEEP[@]}" --reseed-depths "${DEEP[@]}" \
        --reseed-var-frac 0.8 --reseed-events aug1972 oct1989 --reseed-seeds 24
fi

bash "$OUT/run_all.sh"

# merge refuses (SystemExit) if any run left no output; re-run run_all.sh then.
"$PY" paper/spe_depth_kernel.py merge --out "$OUT" --dest "$CAND"
"$PY" paper/spe_depth_kernel.py report --kernel "$CAND" > "$REPORT"
echo "candidate kernel: $CAND"
echo "report:           $REPORT"
echo "push both (git add -f if data/ ignores it) for the laptop comparison."
