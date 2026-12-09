#!/usr/bin/env bash
# Basal-layer probe, polyethylene set (paper/spe_skin_basal_probe.py --set poly).
# Poly walls have no measured most-exposed skin factor. dosimetry judges them on the
# body average, ~2x below what an Al wall of the same areal density gets. This
# measures the cap/basal factor behind 0.5/1/2/5/10/20 g/cm2 CH2 with the bin fold
# (the method now behind every shipped Al/suit row).
#
# Same geometry, layers and sources as run_spe_basal_probe_al.sh. Per-wall bin windows
# span the basal range threshold (10-50, 15-70, 20-100, 40-170, 50-290, 85-420 MeV),
# with ~3.9% log-width bins. Per point: 31 mono nodes + 38-46 bins, 8 seeds, 3480 runs
# in all (~1.2x the Al set). Reuses the thin-set spectrum smoke (rerun if missing).
# Report-only, target-blind: wiring a "polyethylene" SKIN_MAX_FACTOR row is the user's call.
#
# Run on the PC, inside tmux:
#   export TOPAS_G4_DATA_DIR=~/G4Data
#   bash paper/run_spe_basal_probe_poly.sh 2>&1 | tee runs/spe_basal_probe_poly.log
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TOPAS_G4_DATA_DIR:?export TOPAS_G4_DATA_DIR=~/G4Data first}"

PY=.venv/bin/python
TOPAS="${TOPAS:-$HOME/topas/bin/topas}"
SMOKE=runs/spe_basal_smoke
OUT=runs/spe_basal_probe_poly
DEST=paper/spe_skin_basal_probe_poly.json
REPORT=paper/spe_skin_basal_probe_poly_report.txt

# 1. spectrum smoke (aborts the script on FAIL)
if [ ! -f "$SMOKE/ps_smoke.phsp" ]; then
    "$PY" paper/spe_skin_basal_probe.py spectrum-smoke --out "$SMOKE"
    (cd "$SMOKE" && "$TOPAS" run.txt > topas.log 2>&1)
fi
"$PY" paper/spe_skin_basal_probe.py spectrum-check --out "$SMOKE"

# 2. batch
[ -f "$OUT/manifest.json" ] || "$PY" paper/spe_skin_basal_probe.py emit --set poly --out "$OUT"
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
echo "  git commit -m 'spe basal probe poly run' && git push"
