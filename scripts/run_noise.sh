#!/usr/bin/env bash
# full-shot models on the degraded split-C test images -> Dice vs measured SNR, minimum credible SNR.
# Protocol defaults live in noise_eval.py. Resumable per (seed, cell): rerunning skips finished cells. Run from the repo root:
#   bash scripts/run_noise.sh                  # GPU: seeds 0 1 2, then CPU summary + figure
#   SEEDS="0" bash scripts/run_noise.sh        # one seed
# Stops before each seed if $RUNS/STOP exists (a running seed finishes its current cell only if killed externally).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_OFFLINE=1
PY="${PY:-python}"   # run inside the activated sem-fm-bench env, or set PY=/path/to/env/python
RUNS="${SEMI_AI_RUNS:-$(pwd)/../../runs}/sem-fm-bench"
for s in ${SEEDS:-0 1 2}; do
  if [ -f "$RUNS/STOP" ]; then echo "STOP file present ($RUNS/STOP) - not starting seed $s"; exit 0; fi
  echo "=== noise_eval seed $s $(date +%F_%T)"; $PY noise_eval.py --seed "$s" --device cuda
done
$PY noise_eval.py --summarise-only
$PY results/plot_dice_snr.py
$PY results/make_tables.py
echo "=== noise done $(date +%F_%T)"
