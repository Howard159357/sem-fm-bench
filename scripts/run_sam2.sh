#!/usr/bin/env bash
# Sweep: SAM2.1 Hiera-L — zero-shot, encoder fine-tune, LoRA r8, + ablations (same step budget as the ViT arms).
# Run from the repo root in Git Bash:
#   bash scripts/run_sam2.sh                 # main arms: zero-shot (3 prompt settings) + encoder_ft + lora, 4 shots x 3 seeds
#   PART=zero bash scripts/run_sam2.sh       # zero-shot only (minutes)
#   PART=ablation bash scripts/run_sam2.sh   # 6 ablations at 10-shot x 3 seeds + full x seed 0 for p-oracle and
#                                             # enc-frozen+dec only; no checkpoints saved (save_checkpoint=false)
#   DRY=1 bash scripts/run_sam2.sh           # print the commands only
# Stops between runs when $RUNS/STOP exists; already-finished runs (test_metrics.json present) are skipped.
# GPU-hour estimate (SAM2-CD measured 1.01 s/step at batch 2 x accum 4 with trunk checkpointing).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_OFFLINE=1
export HF_HUB_CACHE="${HF_HUB_CACHE:-$(pwd)/../../weights/hf_cache}" TORCH_HOME="${TORCH_HOME:-$(pwd)/../../weights/torch_hub}"
PY="${PY:-python}"   # run inside the activated sem-fm-bench env, or set PY=/path/to/env/python
RUNS="${SEMI_AI_RUNS:-$(pwd)/../../runs}/sem-fm-bench"
PART="${PART:-main}"
SEEDS="${SEEDS:-0 1 2}"
SHOTS="${SHOTS:-1 4 10 full}"
BB=sam2_hiera_l
FILTER='^run |^cache|^trainable|^epoch .*\*|^train time|^zero-shot|^TEST|Error|Traceback'

run_one() {   # run_one <run_name> <hydra overrides...>
  local name="$1"; shift
  if [ -f "$RUNS/STOP" ]; then echo "STOP file present ($RUNS/STOP) - not starting $name"; exit 0; fi
  if [ -f "$RUNS/$name/test_metrics.json" ]; then echo "skip $name (done)"; return 0; fi
  echo "=== $name  $(date +%F_%T)"
  if [ -n "${DRY:-}" ]; then echo "$PY train.py backbone=$BB $*"; else $PY train.py backbone=$BB "$@" | grep -E "$FILTER" || true; fi
}

if [ "$PART" = main ] || [ "$PART" = zero ]; then
  for seed in $SEEDS; do   # main prompt = none; bright, dark and oracle reported side by side
    run_one "${BB}_zero_shot_full_s${seed}"          adapt=zero_shot shot=full seed=$seed
    run_one "${BB}_zero_shot_full_s${seed}_p-bright" adapt=zero_shot shot=full seed=$seed backbone.prompt=bright
    run_one "${BB}_zero_shot_full_s${seed}_p-dark"   adapt=zero_shot shot=full seed=$seed backbone.prompt=dark
    run_one "${BB}_zero_shot_full_s${seed}_p-oracle" adapt=zero_shot shot=full seed=$seed backbone.prompt=oracle
  done
fi
if [ "$PART" = main ]; then
  for adapt in encoder_ft lora; do for shot in $SHOTS; do for seed in $SEEDS; do
    name="${BB}_${adapt}_${shot}_s${seed}"; [ "$shot" != full ] && name="${name}_ss${seed}"
    run_one "$name" adapt=$adapt shot=$shot seed=$seed shot_seed=$seed
  done; done; done
fi
if [ "$PART" = ablation ]; then
  # all six settings at 10-shot x 3 seeds (~5 h); full x 1 seed only for the oracle prompt and
  # the decoder-only setting (~5 h); ablation checkpoints are not kept. n=1 rows are reported without CI (make_tables).
  ABL_SHOT="${ABL_SHOT:-10}"; FULL_SEED="${FULL_SEED:-0}"
  for shot in $ABL_SHOT; do for seed in $SEEDS; do
    sfx=""; [ "$shot" != full ] && sfx="_ss${seed}"
    base="${BB}_encoder_ft_${shot}_s${seed}${sfx}"
    common="shot=$shot seed=$seed shot_seed=$seed save_checkpoint=false"
    run_one "${base}_last4"            adapt=encoder_ft $common adapt.last_n_blocks=4                                  # encoder: last 4 blocks only
    run_one "${base}_enc-frozen_dec"   adapt=encoder_ft $common adapt.encoder_frozen=true adapt.train_decoder=true     # decoder only
    run_one "${base}_dec"              adapt=encoder_ft $common adapt.train_decoder=true                               # encoder + decoder
    run_one "${base}_pe"               adapt=encoder_ft $common adapt.train_prompt_encoder=true                        # encoder + prompt encoder (SegSEM)
    run_one "${base}_p-bright"         adapt=encoder_ft $common backbone.prompt=bright                                 # prompt: bright 5 points
    run_one "${base}_p-oracle"         adapt=encoder_ft $common backbone.prompt=oracle                                 # prompt: oracle (supplementary upper bound)
  done; done
  base="${BB}_encoder_ft_full_s${FULL_SEED}"; common="shot=full seed=$FULL_SEED shot_seed=$FULL_SEED save_checkpoint=false"
  run_one "${base}_p-oracle"         adapt=encoder_ft $common backbone.prompt=oracle                                   # full, 1 seed, no CI
  run_one "${base}_enc-frozen_dec"   adapt=encoder_ft $common adapt.encoder_frozen=true adapt.train_decoder=true       # full, 1 seed, no CI
fi
echo "=== sam2 $PART done $(date +%F_%T)"
