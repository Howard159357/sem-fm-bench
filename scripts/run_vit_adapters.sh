#!/usr/bin/env bash
# Sweep: ImageNet ViT-B/16 and DINOv2 ViT-B/14 x {linear_head, lora r8} x shot {1,4,10,full} x 3 seeds.
# k-shot runs use shot_seed = split seed (3 (split, sample) pairs per shot). 48 runs. Run from the repo root in Git Bash:
#   bash scripts/run_vit_adapters.sh                 # everything
#   bash scripts/run_vit_adapters.sh linear_head     # one adapter
#   DRY=1 bash scripts/run_vit_adapters.sh           # print the commands only
#   NAME_SUFFIX=_ld0.65 EXTRA="adapt.layer_decay=0.65" BACKBONES="imagenet_vitb16 mae_carinthia" bash scripts/run_vit_adapters.sh full_ft   # layer decay
# Each run appends one row to results/raw_csv/segmentation.csv; rerun `python results/make_tables.py` and
# `python results/plot_shot_curve.py` afterwards. Already-finished runs (test_metrics.json present) are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
export HF_HUB_CACHE="${HF_HUB_CACHE:-$(pwd)/../../weights/hf_cache}" TORCH_HOME="${TORCH_HOME:-$(pwd)/../../weights/torch_hub}"
PY="${PY:-python}"   # run inside the activated sem-fm-bench env, or set PY=/path/to/env/python
RUNS="${SEMI_AI_RUNS:-$(pwd)/../../runs}/sem-fm-bench"
ADAPTS="${1:-linear_head lora}"
BACKBONES="${BACKBONES:-imagenet_vitb16 dinov2_vitb14}"
SHOTS="${SHOTS:-1 4 10 full}"
SEEDS="${SEEDS:-0 1 2}"
for adapt in $ADAPTS; do for bb in $BACKBONES; do for shot in $SHOTS; do for seed in $SEEDS; do
  name="${bb}_${adapt}_${shot}_s${seed}"; [ "$shot" != full ] && name="${name}_ss${seed}"
  name="${name}${NAME_SUFFIX:-}"       # e.g. NAME_SUFFIX=_ld0.65 with EXTRA="adapt.layer_decay=0.65"; must match train.run_name_of
  if [ -f "$RUNS/STOP" ]; then echo "STOP file present ($RUNS/STOP) - not starting $name"; break 4; fi
  if [ -f "$RUNS/$name/test_metrics.json" ]; then echo "skip $name (done)"; continue; fi
  cmd="$PY train.py backbone=$bb adapt=$adapt shot=$shot seed=$seed shot_seed=$seed ${EXTRA:-}"
  echo "=== $name  $(date +%F_%T)"
  if [ -n "${DRY:-}" ]; then echo "$cmd"; else $cmd | grep -E "^run |^cache|^trainable|^epoch .*\*|^train time|^TEST|Error|Traceback" || true; fi
done; done; done; done
echo "=== sweep done $(date +%F_%T)"
