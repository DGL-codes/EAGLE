#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

BACKBONE_DIR="${BACKBONE_DIR:-${ROOT_DIR}/third_party/ZipZap}"
BIZDATE="${BIZDATE:-eagle_core}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/outputs/zipzap}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/zipzap_eagle}"
GRAPHSAGE_INIT="${GRAPHSAGE_INIT:-${ROOT_DIR}/outputs/graphsage_embeddings_${BIZDATE}.pt}"
VOCAB_FILE="${VOCAB_FILE:-${DATA_DIR}/vocab.${BIZDATE}}"
ZIPZAP_CONFIG="${ZIPZAP_CONFIG:-${ROOT_DIR}/configs/zipzap_embedding_config.json}"
GRAPH_INIT_NPZ="${GRAPH_INIT_NPZ:-${OUTPUT_DIR}/graph_init_${BIZDATE}.npz}"
GRAPH_INIT_SUMMARY="${GRAPH_INIT_SUMMARY:-${OUTPUT_DIR}/graph_init_${BIZDATE}.json}"

mkdir -p "${OUTPUT_DIR}"

echo "[ZipZap + EAGLE] Building ZipZap graph-init artifact"
"${PYTHON_BIN}" "${ROOT_DIR}/adapters/zipzap/build_graph_init.py" \
  --graphsage_init "${GRAPHSAGE_INIT}" \
  --vocab_file "${VOCAB_FILE}" \
  --bert_config_file "${ZIPZAP_CONFIG}" \
  --output "${GRAPH_INIT_NPZ}" \
  --summary_output "${GRAPH_INIT_SUMMARY}" \
  --random_seed "${SEED:-42}"

if [[ "${RUN_ZIPZAP_PRETRAIN:-0}" != "1" ]]; then
  cat <<MSG

Graph-init artifact created:
  ${GRAPH_INIT_NPZ}

Run ZipZap pretraining with --graph_init_npz pointing to this file.
RUN_ZIPZAP_PRETRAIN=1 launches ZipZap pretraining from this script.
MSG
  exit 0
fi

cd "${BACKBONE_DIR}/Model"
"${PYTHON_BIN}" run_pretrain.py \
  --bert_config_file "${ZIPZAP_CONFIG}" \
  --data_dir "${DATA_DIR}" \
  --vocab_filename "$(basename "${VOCAB_FILE}")" \
  --train_input_file "${TRAIN_INPUT_FILE:-${DATA_DIR}/train.tfrecord}" \
  --test_input_file "${TEST_INPUT_FILE:-${DATA_DIR}/test.tfrecord}" \
  --checkpointDir "${CHECKPOINT_DIR:-${OUTPUT_DIR}/ckpt}" \
  --signature "${SIGNATURE:-zipzap_eagle}" \
  --max_seq_length "${MAX_SEQ_LENGTH:-29}" \
  --masked_lm_prob "${MASKED_LM_PROB:-0.8}" \
  --batch_size "${BATCH_SIZE:-256}" \
  --epoch "${EPOCHS:-5}" \
  --learning_rate "${LR:-0.0001}" \
  --save_checkpoints_steps "${SAVE_CHECKPOINTS_STEPS:-8000}" \
  --neg_strategy "${NEG_STRATEGY:-zip}" \
  --neg_sample_num "${NEG_SAMPLE_NUM:-5000}" \
  --cross_share "${CROSS_SHARE:-true}" \
  --train_seed "${SEED:-42}" \
  --graph_init_npz "${GRAPH_INIT_NPZ}"
