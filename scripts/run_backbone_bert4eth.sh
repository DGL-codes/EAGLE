#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

BACKBONE_DIR="${BACKBONE_DIR:-${ROOT_DIR}/third_party/BERT4ETH}"
BIZDATE="${BIZDATE:-eagle_core}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/outputs/bert4eth}"
CKPT_DIR="${CKPT_DIR:-${ROOT_DIR}/outputs/bert4eth_eagle_ckpt}"
GRAPHSAGE_INIT="${GRAPHSAGE_INIT:-${ROOT_DIR}/outputs/graphsage_embeddings_${BIZDATE}.pt}"

NUM_EPOCHS="${NUM_EPOCHS:-40}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-100}"
MASKED_LM_PROB="${MASKED_LM_PROB:-0.4}"
LR="${LR:-0.0001}"
SEED="${SEED:-42}"

if [[ -f "${BACKBONE_DIR}/pretrain/run_pretrain.py" ]]; then
  echo "[BERT4ETH + EAGLE] Running PyTorch BERT4ETH-style pretraining"
  cd "${BACKBONE_DIR}"
  "${PYTHON_BIN}" pretrain/run_pretrain.py \
    --bizdate "${BIZDATE}" \
    --data_dir "${DATA_DIR}" \
    --ckpt_dir "${CKPT_DIR}" \
    --graphsage_init "${GRAPHSAGE_INIT}" \
    --num_epochs "${NUM_EPOCHS}" \
    --train_batch_size "${TRAIN_BATCH_SIZE}" \
    --max_seq_length "${MAX_SEQ_LENGTH}" \
    --mask_strategy bert \
    --masked_lm_prob "${MASKED_LM_PROB}" \
    --lr "${LR}" \
    --global_seed "${SEED}"
elif [[ -f "${BACKBONE_DIR}/Model/run_pretrain.py" ]]; then
  cat <<'MSG'
Detected the upstream TF1 BERT4ETH layout.

Before running pretraining, insert adapters/bert4eth/tensorflow_runtime_init.py
into Model/run_pretrain.py:
  1. import build_graphsage_init_op
  2. add a --graphsage_init flag
  3. after sess.run(tf.global_variables_initializer()), run the returned assign op
     on bert_model.get_embedding_table()

Then rerun this script with BACKBONE_DIR pointing to that patched copy.
MSG
  exit 2
else
  echo "Cannot find a supported BERT4ETH layout under ${BACKBONE_DIR}" >&2
  exit 2
fi
