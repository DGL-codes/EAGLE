#!/usr/bin/env bash
set -euo pipefail

cat <<'MSG'
EAGLE integration entry points:
  - adapters/bert4eth/tensorflow_runtime_init.py for TF1 BERT4ETH-style code
  - adapters/bert4eth/graphsage_token_init.py for PyTorch BERT4ETH-style code
  - adapters/zipzap/build_graph_init.py and runtime_graph_init.py for ZipZap
  - adapters/igt4eth/graphsage_token_init.py for IGT4ETH
MSG
