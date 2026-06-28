# EAGLE

EAGLE is an Entity-Aware Graph-Initialized Ledger Encoder for Ethereum account
representation learning. It is a plug-in initialization module: EAGLE first
constructs high-precision entity labels from exchange-mediated transaction
patterns, trains a two-layer GraphSAGE encoder with entity-supervised InfoNCE,
and uses the resulting address embeddings to initialize compatible backbone
address-token embeddings.

## Structure

```text
eagle/                 Core EAGLE pipeline
  entity_clustering.py
  build_transaction_graph.py
  train_graphsage.py
adapters/              Minimal integration points for backbones
  bert4eth/
  zipzap/
  igt4eth/
configs/               Paper hyperparameters and path conventions
scripts/               Clean run scripts
docs/                  Data and third-party notes
```

## Setup

```bash
pip install -r requirements.txt
```

PyTorch and PyG installation can depend on CUDA and platform versions.

## Data

Prepare the transaction CSVs and exchange resources described in `docs/DATA.md`,
or point `DATA_DIR` and `RESOURCE_DIR` to the prepared data directory.

## Run EAGLE Graph Training

```bash
bash scripts/run_eagle_graph.sh
```

Useful environment overrides:

```bash
DATA_DIR=data RESOURCE_DIR=data DEVICE=cuda BIZDATE=eagle_core bash scripts/run_eagle_graph.sh
```

Expected outputs:

```text
outputs/entity_mapping.pkl
outputs/exchange_mapping.pkl
outputs/transaction_graph_eagle_core.pt
outputs/graphsage_model_eagle_core.pth
outputs/graphsage_embeddings_eagle_core.pt
```

### Precomputed Artifacts

If you only need to reproduce the backbone initialization without rebuilding the
EAGLE graph artifacts, download `eagle_core_artifacts.tar` from Google Drive:

```text
https://drive.google.com/file/d/1qdl3Jtd-yqqB3KlKLFS15XJAa_fislS-/view?usp=sharing
```

Extract the archive and place the `outputs/` directory under the EAGLE project
root:

```bash
tar -xf eagle_core_artifacts.tar
cp -r eagle_core_for_google_drive_20260628/outputs ./
```

After extraction, the project should contain:

```text
outputs/entity_mapping.pkl
outputs/exchange_mapping.pkl
outputs/transaction_graph_eagle_core.pt
outputs/graphsage_model_eagle_core.pth
outputs/graphsage_embeddings_eagle_core.pt
```

The default GraphSAGE hyperparameters follow the paper runs: hidden size 64,
output size 64, dropout 0.3, temperature 0.07, learning rate 1e-3, weight decay
1e-5, 200 epochs, 10 steps per epoch, anchor batch size 8192, patience 15, seed
42.

## Use with Backbones

Clone third-party backbones if you want local runnable copies:

```bash
bash scripts/clone_backbones.sh
```

BERT4ETH-style PyTorch code can import
`adapters/bert4eth/graphsage_token_init.py` and initialize
`model.embedding.token_embed.weight` from
`outputs/graphsage_embeddings_eagle_core.pt`. TF1 BERT4ETH-style code can use
`adapters/bert4eth/tensorflow_runtime_init.py` after global variable
initialization.

ZipZap uses a frequency-aware factorized embedding. First convert the EAGLE
GraphSAGE output into a ZipZap `.npz` artifact:

```bash
bash scripts/run_backbone_zipzap.sh
```

Then pass the generated `.npz` to ZipZap pretraining through `--graph_init_npz`.

IGT4ETH-style PyTorch code can import `adapters/igt4eth/graphsage_token_init.py`
or pass the same `graphsage_embeddings_eagle_core.pt` to a backbone that already
supports a `--graphsage_init` argument.

## Reproducibility Notes

The configs in `configs/` record the hyperparameters used for the paper variants
with BERT4ETH, ZipZap, and IGT4ETH. Use them as the canonical settings for the
reported EAGLE variants.
