#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

BACKBONE_DIR="${BACKBONE_DIR:-${ROOT_DIR}/third_party/IGT4ETH}"
BIZDATE="${BIZDATE:-eagle_core}"
CACHE_DIR="${CACHE_DIR:-${ROOT_DIR}/outputs/igt4eth_cache/${BIZDATE}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${ROOT_DIR}/outputs/igt4eth_eagle_ckpt}"
GRAPHSAGE_INIT="${GRAPHSAGE_INIT:-${ROOT_DIR}/outputs/graphsage_embeddings_${BIZDATE}.pt}"

if [[ ! -f "${BACKBONE_DIR}/Model/run_protocol_pretrain.py" ]]; then
  echo "Cannot find IGT4ETH Model/run_protocol_pretrain.py under ${BACKBONE_DIR}" >&2
  exit 2
fi

if [[ -z "${EOA2SEQ_PATH:-}" ]]; then
  echo "EOA2SEQ_PATH is required and must point to the canonical IGT4ETH eoa2seq pickle." >&2
  exit 2
fi

cd "${BACKBONE_DIR}/Model"
"${PYTHON_BIN}" run_protocol_pretrain.py \
  --eoa2seq_path "${EOA2SEQ_PATH}" \
  --bizdate "${BIZDATE}" \
  --cache_dir "${CACHE_DIR}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --graphsage_init "${GRAPHSAGE_INIT}" \
  --graphsage_init_scale "${GRAPHSAGE_INIT_SCALE:-1.0}" \
  --graphsage_init_min_coverage "${GRAPHSAGE_INIT_MIN_COVERAGE:-500000}" \
  --seed "${SEED:-42}" \
  --num_epochs "${NUM_EPOCHS:-30}" \
  --train_batch_size "${TRAIN_BATCH_SIZE:-64}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-2}" \
  --eval_batch_size "${EVAL_BATCH_SIZE:-256}" \
  --max_seq_length "${MAX_SEQ_LENGTH:-100}" \
  --hidden_size "${HIDDEN_SIZE:-64}" \
  --num_hidden_layers "${NUM_HIDDEN_LAYERS:-8}" \
  --num_attention_heads "${NUM_ATTENTION_HEADS:-8}"
