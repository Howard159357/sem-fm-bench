#!/usr/bin/env bash
# in-domain MAE pre-training, one MAE per split seed (train images of A_seed{s} only;
# native-scale 224 crops + flips/90-degree rotations, mask 0.75, patch 16, 1000 epochs), then full fine-tuning
# + UPerNet of ImageNet ViT-B/16 and MAE ViT-B/16 at shots {1,4,10,full} x seeds {0,1,2} (24 runs, each MAE run uses
# its own seed's MAE). Run from the repo root in Git Bash:
#   bash scripts/run_mae.sh                 # everything (resumes: finished pre-training / runs are skipped)
#   PART=pretrain bash scripts/run_mae.sh   # MAE only
#   PART=finetune bash scripts/run_mae.sh   # fine-tuning only (needs the three exported MAEs)
# Stop: touch ../../runs/sem-fm-bench/STOP  -> pre-training saves a checkpoint at the end of the current epoch and
# exits; fine-tuning stops between runs. Rerun the same command to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_OFFLINE=1
export HF_HUB_CACHE="${HF_HUB_CACHE:-$(pwd)/../../weights/hf_cache}" TORCH_HOME="${TORCH_HOME:-$(pwd)/../../weights/torch_hub}"
PY="${PY:-python}"   # run inside the activated sem-fm-bench env, or set PY=/path/to/env/python
RUNS="${SEMI_AI_RUNS:-$(pwd)/../../runs}/sem-fm-bench"
WEIGHTS="${SEMI_AI_WEIGHTS:-$(pwd)/../../weights}"
PART="${PART:-all}"
SEEDS="${SEEDS:-0 1 2}"

if [ "$PART" = all ] || [ "$PART" = pretrain ]; then
  for s in $SEEDS; do
    if [ -f "$WEIGHTS/mae-carinthia/mae_vitb16_carinthia_s$s.pth" ]; then echo "skip MAE seed $s (exported)"; continue; fi
    if [ -f "$RUNS/STOP" ]; then echo "STOP file present - not starting MAE seed $s"; exit 0; fi
    echo "=== MAE pre-training split seed $s  $(date +%F_%T)"
    if [ -n "${DRY:-}" ]; then echo "$PY backbones/mae/pretrain.py --mode native --split-seed $s"; continue; fi
    $PY backbones/mae/pretrain.py --mode native --split-seed "$s" 2>&1 | grep --line-buffered -vE "Redirects|warnings.warn"
    if [ -f "$RUNS/STOP" ]; then echo "STOP file present - stopped during MAE seed $s"; exit 0; fi
  done
fi
if [ "$PART" = all ] || [ "$PART" = finetune ]; then
  for s in $SEEDS; do
    [ -f "$WEIGHTS/mae-carinthia/mae_vitb16_carinthia_s$s.pth" ] || [ -n "${DRY:-}" ] || { echo "MAE seed $s not exported yet - fine-tuning not started"; exit 1; }
  done
  BACKBONES="imagenet_vitb16 mae_carinthia" SEEDS="$SEEDS" bash scripts/run_vit_adapters.sh full_ft
fi
echo "=== mae $PART done $(date +%F_%T)"
