#!/usr/bin/env bash
# Sky-facing skin tally (paper/spe_skin_cap.py): cap / body-averaged SPE skin dose.
#
# Same run as the shipped r15 SPE kernel (Al wall, D/I/N, 31-node base grid,
# 8 seeds) at Al 0/2/5/10/20 g/cm2 + EVA suit 0.25, with the 0-5 mm skin shell split
# into zenith bands (0-30 = sky cap, 30-60, 60-90, 90-180 deg) x depth layers
# (0-50 um, 50-100 um basal, 0.1-5 mm). 1488 runs. Report-only, target-blind.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_skincap.sh 2>&1 | tee runs/spe_skincap.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PY=.venv/bin/python
OUT=runs/spe_skincap
DEST=paper/spe_skin_cap.json
REPORT=paper/spe_skin_cap_report.txt

[ -f "$OUT/manifest.json" ] || "$PY" paper/spe_skin_cap.py emit --out "$OUT"
if [ -f "$OUT/.done" ]; then
    echo "batch $OUT already done"
else
    bash "$OUT/run_all.sh"
    touch "$OUT/.done"
fi
"$PY" paper/spe_skin_cap.py collect --out "$OUT" --dest "$DEST"
"$PY" paper/spe_skin_cap.py report --kernel "$DEST" --write "$REPORT"

echo
echo "done. Send back (laptop):"
echo "  git add $DEST $REPORT"
echo "  git commit -m 'spe skin cap run' && git push"
