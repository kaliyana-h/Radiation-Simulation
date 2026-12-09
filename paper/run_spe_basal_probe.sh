#!/usr/bin/env bash
# Basal-layer probe (paper/spe_skin_basal_probe.py): is the EVA-suit most-exposed
# skin factor (basal 8.17 Aug-72) a node-grid artefact?
#
# Same r15 phantom + ring sources as spe_skin_cap, at EVA suit 0.25 and Al 0.25/0.5/1.0
# g/cm2, skin shell split 0-10-25-50-75-100 um / 0.2-0.5-5 mm x 4 zenith bands. Per point:
# 31 mono nodes + 36 uniform-energy bins over 10-40 MeV, 8 seeds -> 2144 runs.
# Step 1 is a single vacuum run that checks the TOPAS Continuous spectrum really samples
# uniformly before the batch is spent. Report-only, target-blind.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_basal_probe.sh 2>&1 | tee runs/spe_basal_probe.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PY=.venv/bin/python
TOPAS="${TOPAS:-$HOME/topas/bin/topas}"
SMOKE=runs/spe_basal_smoke
OUT=runs/spe_basal_probe
DEST=paper/spe_skin_basal_probe.json
REPORT=paper/spe_skin_basal_probe_report.txt

# 1. spectrum smoke (aborts the script on FAIL)
if [ ! -f "$SMOKE/ps_smoke.phsp" ]; then
    "$PY" paper/spe_skin_basal_probe.py spectrum-smoke --out "$SMOKE"
    (cd "$SMOKE" && "$TOPAS" run.txt > topas.log 2>&1)
fi
"$PY" paper/spe_skin_basal_probe.py spectrum-check --out "$SMOKE"

# 2. batch
[ -f "$OUT/manifest.json" ] || "$PY" paper/spe_skin_basal_probe.py emit --out "$OUT"
if [ -f "$OUT/.done" ]; then
    echo "batch $OUT already done"
else
    bash "$OUT/run_all.sh"
    touch "$OUT/.done"
fi
"$PY" paper/spe_skin_basal_probe.py collect --out "$OUT" --dest "$DEST"
"$PY" paper/spe_skin_basal_probe.py report --kernel "$DEST" --write "$REPORT"

echo
echo "done. Send back (laptop):"
echo "  git add $DEST $REPORT"
echo "  git commit -m 'spe basal probe run' && git push"
