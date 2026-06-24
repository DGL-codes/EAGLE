#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

BIZDATE="${BIZDATE:-eagle_core}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data}"
RESOURCE_DIR="${RESOURCE_DIR:-${DATA_DIR}}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"

HIDDEN_DIM="${HIDDEN_DIM:-64}"
OUT_DIM="${OUT_DIM:-64}"
DROPOUT="${DROPOUT:-0.3}"
TEMPERATURE="${TEMPERATURE:-0.07}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.00001}"
EPOCHS="${EPOCHS:-200}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-10}"
ANCHOR_BATCH_SIZE="${ANCHOR_BATCH_SIZE:-8192}"
PATIENCE="${PATIENCE:-15}"
EVAL_EVERY="${EVAL_EVERY:-5}"

ERC20_FLAG=()
case "${ERC20:-0}" in
  1|true|TRUE|yes|YES) ERC20_FLAG=(--erc20) ;;
esac

mkdir -p "${OUTPUT_DIR}"

ENTITY_MAPPING="${OUTPUT_DIR}/entity_mapping.pkl"
EXCHANGE_MAPPING="${OUTPUT_DIR}/exchange_mapping.pkl"
GRAPH_PATH="${OUTPUT_DIR}/transaction_graph_${BIZDATE}.pt"
MODEL_PATH="${OUTPUT_DIR}/graphsage_model_${BIZDATE}.pth"
EMBEDDING_PATH="${OUTPUT_DIR}/graphsage_embeddings_${BIZDATE}.pt"

echo "[EAGLE] Step 1/3: entity clustering"
"${PYTHON_BIN}" "${ROOT_DIR}/eagle/entity_clustering.py" \
  --data_dir "${DATA_DIR}" \
  --resource_dir "${RESOURCE_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  "${ERC20_FLAG[@]}"

echo "[EAGLE] Step 2/3: transaction graph construction"
"${PYTHON_BIN}" "${ROOT_DIR}/eagle/build_transaction_graph.py" \
  --bizdate "${BIZDATE}" \
  --data_dir "${DATA_DIR}" \
  --resource_dir "${RESOURCE_DIR}" \
  --entity_mapping_path "${ENTITY_MAPPING}" \
  --exchange_mapping_path "${EXCHANGE_MAPPING}" \
  --output_path "${GRAPH_PATH}" \
  "${ERC20_FLAG[@]}"

echo "[EAGLE] Step 3/3: GraphSAGE + InfoNCE training"
"${PYTHON_BIN}" "${ROOT_DIR}/eagle/train_graphsage.py" \
  --bizdate "${BIZDATE}" \
  --graph_path "${GRAPH_PATH}" \
  --output_model_path "${MODEL_PATH}" \
  --output_embeddings_path "${EMBEDDING_PATH}" \
  --device "${DEVICE}" \
  --hidden_dim "${HIDDEN_DIM}" \
  --out_dim "${OUT_DIM}" \
  --dropout "${DROPOUT}" \
  --temperature "${TEMPERATURE}" \
  --lr "${LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --epochs "${EPOCHS}" \
  --steps_per_epoch "${STEPS_PER_EPOCH}" \
  --anchor_batch_size "${ANCHOR_BATCH_SIZE}" \
  --patience "${PATIENCE}" \
  --eval_every "${EVAL_EVERY}" \
  --seed "${SEED}"

echo "[EAGLE] Done"
echo "  entity_mapping: ${ENTITY_MAPPING}"
echo "  exchange_mapping: ${EXCHANGE_MAPPING}"
echo "  graph: ${GRAPH_PATH}"
echo "  model: ${MODEL_PATH}"
echo "  embeddings: ${EMBEDDING_PATH}"
