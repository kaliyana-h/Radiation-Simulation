#!/usr/bin/env bash
# Basal-layer probe, aluminium set (paper/spe_skin_basal_probe.py --set al): bin-fold
# check of the shipped SKIN_MAX_FACTOR aluminium rows (0/2/5/10/20 g/cm2), which still
# come from the 31-node fold. The thin-set run (7240229) found the node fold reads the
# basal factor 15-31% high at 0.25-1 g/cm2.
#
# Same geometry, layers and sources as run_spe_basal_probe.sh. Each wall gets its own
# bin window spanning its basal range threshold (10-40, 20-85, 30-140, 50-240, 70-350
# MeV), with ~3.9% log-width bins. Per point: 31 mono nodes + 36-42 bins, 8 seeds,
# 2816 runs in all. Reuses the spectrum smoke of the thin set (rerun if missing).
# Report-only, target-blind.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_basal_probe_al.sh 2>&1 | tee runs/spe_basal_probe_al.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PY=.venv/bin/python
TOPAS="${TOPAS:-$HOME/topas/bin/topas}"
SMOKE=runs/spe_basal_smoke
OUT=runs/spe_basal_probe_al
DEST=paper/spe_skin_basal_probe_al.json
REPORT=paper/spe_skin_basal_probe_al_report.txt

# 1. spectrum smoke (aborts the script on FAIL)
if [ ! -f "$SMOKE/ps_smoke.phsp" ]; then
    "$PY" paper/spe_skin_basal_probe.py spectrum-smoke --out "$SMOKE"
    (cd "$SMOKE" && "$TOPAS" run.txt > topas.log 2>&1)
fi
"$PY" paper/spe_skin_basal_probe.py spectrum-check --out "$SMOKE"

# 2. batch
[ -f "$OUT/manifest.json" ] || "$PY" paper/spe_skin_basal_probe.py emit --set al --out "$OUT"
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
echo "  git commit -m 'spe basal probe al run' && git push"
