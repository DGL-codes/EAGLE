"""TensorFlow runtime hook for EAGLE -> BERT4ETH token initialization.

Use this with TF1-style BERT4ETH code after the word embedding variable is
created and after global variable initialization has run.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_graphsage_payload(path):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to read EAGLE GraphSAGE artifacts. "
            "Install torch in the BERT4ETH runtime or pre-convert the payload."
        ) from exc

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")

    if not isinstance(payload, dict) or "embeddings" not in payload or "addr_to_idx" not in payload:
        raise ValueError("GraphSAGE artifact must contain 'embeddings' and 'addr_to_idx'.")

    embeddings = payload["embeddings"]
    if hasattr(embeddings, "detach"):
        embeddings = embeddings.detach().cpu().numpy()
    embeddings = np.asarray(embeddings, dtype=np.float32)
    addr_to_idx = {str(addr).strip().lower(): int(idx) for addr, idx in payload["addr_to_idx"].items()}
    return embeddings, addr_to_idx


def build_graphsage_init_op(
    graphsage_init,
    vocab,
    embedding_table,
    tf,
    min_coverage=1,
    scale=1.0,
    special_tokens=None,
):
    """Build a TF scatter update op for matched BERT4ETH address embeddings."""
    if not graphsage_init:
        return None, None
    path = os.path.abspath(graphsage_init)
    if not os.path.exists(path):
        raise ValueError("graphsage_init does not exist: {}".format(path))

    embeddings, addr_to_idx = _load_graphsage_payload(path)
    table_shape = embedding_table.shape.as_list()
    if len(table_shape) != 2:
        raise ValueError("embedding_table must be rank-2, got shape {}".format(table_shape))
    if int(embeddings.shape[1]) != int(table_shape[1]):
        raise ValueError(
            "GraphSAGE dim {} does not match BERT4ETH embedding dim {}.".format(
                int(embeddings.shape[1]), int(table_shape[1])
            )
        )

    token_to_ids = getattr(vocab, "token_to_ids", None)
    if not isinstance(token_to_ids, dict) or not token_to_ids:
        raise ValueError("vocab must expose a non-empty token_to_ids dict.")

    special = set(special_tokens or getattr(vocab, "special_tokens", []))
    indices = []
    values = []
    missing = 0
    skipped_special = 0
    out_of_range = 0

    for token, vocab_id in token_to_ids.items():
        if token in special:
            skipped_special += 1
            continue
        token_id = int(vocab_id)
        if token_id < 0 or token_id >= int(table_shape[0]):
            out_of_range += 1
            continue
        node_idx = addr_to_idx.get(str(token).strip().lower())
        if node_idx is None:
            missing += 1
            continue
        indices.append(token_id)
        values.append(embeddings[node_idx] * float(scale))

    matched = len(indices)
    if matched < int(min_coverage):
        raise ValueError("GraphSAGE init coverage too small: {} < {}".format(matched, int(min_coverage)))

    indices_np = np.asarray(indices, dtype=np.int32)
    values_np = np.asarray(values, dtype=np.float32)
    assign_op = tf.scatter_update(embedding_table, indices_np, values_np, name="eagle_graphsage_init")
    meta = {
        "enabled": True,
        "path": path,
        "sha256": file_sha256(path),
        "matched_tokens": int(matched),
        "total_vocab_tokens": int(len(token_to_ids)),
        "skipped_special_tokens": int(skipped_special),
        "missing_address_tokens": int(missing),
        "out_of_range_vocab_ids": int(out_of_range),
        "graph_nodes": int(len(addr_to_idx)),
        "embedding_dim": int(embeddings.shape[1]),
        "scale": float(scale),
    }
    return assign_op, meta
