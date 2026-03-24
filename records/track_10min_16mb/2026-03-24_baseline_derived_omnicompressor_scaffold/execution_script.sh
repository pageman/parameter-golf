#!/usr/bin/env bash
set -euo pipefail

cd /workspace/parameter-golf

NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}" \
RUN_ID="${RUN_ID:-2026-03-24_baseline_derived_omnicompressor_scaffold}" \
DATA_PATH="${DATA_PATH:-/workspace/parameter-golf/data/datasets/fineweb10B_sp1024}" \
TOKENIZER_PATH="${TOKENIZER_PATH:-/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model}" \
VOCAB_SIZE="${VOCAB_SIZE:-1024}" \
MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-600}" \
TRAIN_LOG_EVERY="${TRAIN_LOG_EVERY:-50}" \
VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-200}" \
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" \
  "./records/track_10min_16mb/2026-03-24_baseline_derived_omnicompressor_scaffold/train_gpt.py" | tee "./records/track_10min_16mb/2026-03-24_baseline_derived_omnicompressor_scaffold/train.log"
