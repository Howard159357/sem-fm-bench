#!/usr/bin/env bash
# frozen-feature open-world clustering (split B + all images) and MIIC anomaly detection.
# Protocol defaults live in openworld.py / anomaly_miic.py. Run from the repo root in Git Bash:
#   bash scripts/run_openworld_miic.sh            # GPU: Carinthia embeddings, then MIIC kNN (needs results/raw_csv/miic_duplicates.csv)
#   PART=cluster bash scripts/run_openworld_miic.sh   # CPU: k-means / silhouette on the cached embeddings -> openworld.csv
# Stops before each stage if $RUNS/STOP exists.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_OFFLINE=1
PY="${PY:-python}"   # run inside the activated sem-fm-bench env, or set PY=/path/to/env/python
RUNS="${SEMI_AI_RUNS:-$(pwd)/../../runs}/sem-fm-bench"
PART="${PART:-gpu}"
stop() { if [ -f "$RUNS/STOP" ]; then echo "STOP file present ($RUNS/STOP) - not starting $1"; exit 0; fi; }
if [ "$PART" = gpu ]; then
  [ -f results/raw_csv/miic_duplicates.csv ] || { echo "run: python anomaly_miic.py dedup (CPU) first"; exit 1; }
  stop "openworld extract"; echo "=== openworld extract $(date +%F_%T)"; $PY openworld.py extract --device cuda
  stop "anomaly_miic run";  echo "=== anomaly_miic run $(date +%F_%T)";  $PY anomaly_miic.py run --device cuda
else
  echo "=== openworld cluster $(date +%F_%T)"; $PY openworld.py cluster
fi
echo "=== openworld_miic $PART done $(date +%F_%T)"
