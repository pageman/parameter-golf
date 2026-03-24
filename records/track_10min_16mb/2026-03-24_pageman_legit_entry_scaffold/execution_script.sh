#!/usr/bin/env bash
set -euo pipefail

cd /workspace/parameter-golf

NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}" \
SEED="${SEED:-1337}" \
RUN_ID="${RUN_ID:-pageman_11l_ema_gptqlite_seed${SEED}}" \
DATA_PATH="${DATA_PATH:-/workspace/parameter-golf/data/datasets/fineweb10B_sp1024}" \
TOKENIZER_PATH="${TOKENIZER_PATH:-/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model}" \
VOCAB_SIZE="${VOCAB_SIZE:-1024}" \
MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-600}" \
TRAIN_LOG_EVERY="${TRAIN_LOG_EVERY:-500}" \
VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-4000}" \
TRAIN_BATCH_TOKENS="${TRAIN_BATCH_TOKENS:-786432}" \
TRAIN_SEQ_LEN="${TRAIN_SEQ_LEN:-2048}" \
EVAL_SEQ_LEN="${EVAL_SEQ_LEN:-2048}" \
WARMDOWN_ITERS="${WARMDOWN_ITERS:-3500}" \
NUM_LAYERS="${NUM_LAYERS:-11}" \
MODEL_DIM="${MODEL_DIM:-512}" \
NUM_HEADS="${NUM_HEADS:-8}" \
NUM_KV_HEADS="${NUM_KV_HEADS:-4}" \
MLP_MULT="${MLP_MULT:-3.0}" \
EVAL_STRIDE="${EVAL_STRIDE:-64}" \
MUON_WD="${MUON_WD:-0.04}" \
ADAM_WD="${ADAM_WD:-0.04}" \
LATE_QAT_THRESHOLD="${LATE_QAT_THRESHOLD:-0.15}" \
XSA_LAST_N="${XSA_LAST_N:-4}" \
ROPE_DIMS="${ROPE_DIMS:-16}" \
LN_SCALE="${LN_SCALE:-1}" \
BIGRAM_VOCAB_SIZE="${BIGRAM_VOCAB_SIZE:-2048}" \
BIGRAM_DIM="${BIGRAM_DIM:-128}" \
VE_ENABLED="${VE_ENABLED:-1}" \
VE_DIM="${VE_DIM:-128}" \
VE_LAYERS="${VE_LAYERS:-9,10}" \
INT6_GPTQ_CLIP_PERCENTILES="${INT6_GPTQ_CLIP_PERCENTILES:-0.9990,0.9995,0.99975,0.9999,0.99995,0.99999,0.999995,1.0}" \
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" \
  "./records/track_10min_16mb/2026-03-24_pageman_legit_entry_scaffold/train_gpt.py" | tee "./records/track_10min_16mb/2026-03-24_pageman_legit_entry_scaffold/train.log"
