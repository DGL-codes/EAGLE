"""Minimal PyTorch adapter for EAGLE -> BERT4ETH-style token embeddings.

The adapter expects an EAGLE GraphSAGE artifact with:
  - embeddings: Tensor/array shaped [num_graph_nodes, hidden_size]
  - addr_to_idx: dict mapping lowercase address strings to graph row ids

It mutates the provided embedding weight in place and returns a coverage report.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Tuple

import torch


def _safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_graphsage_payload(path: str) -> Tuple[torch.Tensor, Dict[str, int]]:
    payload = _safe_torch_load(path)
    if not isinstance(payload, MutableMapping) or "embeddings" not in payload or "addr_to_idx" not in payload:
        raise ValueError("GraphSAGE artifact must contain 'embeddings' and 'addr_to_idx'.")

    embeddings = payload["embeddings"]
    if not torch.is_tensor(embeddings):
        embeddings = torch.as_tensor(embeddings)
    embeddings = embeddings.detach().cpu().to(torch.float32)
    addr_to_idx = {str(addr).strip().lower(): int(idx) for addr, idx in payload["addr_to_idx"].items()}
    return embeddings, addr_to_idx


def apply_graphsage_token_init(
    embedding_weight: torch.Tensor,
    token_to_ids: Mapping[str, int],
    graphsage_init: str,
    special_tokens: Optional[Iterable[str]] = None,
    min_coverage: int = 1,
    scale: float = 1.0,
) -> dict:
    """Initialize matched address token rows from EAGLE GraphSAGE embeddings."""
    path = os.path.abspath(graphsage_init)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    embeddings, addr_to_idx = load_graphsage_payload(path)
    if int(embeddings.shape[1]) != int(embedding_weight.shape[1]):
        raise ValueError(
            f"GraphSAGE dim {int(embeddings.shape[1])} does not match token embedding dim "
            f"{int(embedding_weight.shape[1])}."
        )

    special = set(special_tokens or [])
    matched = 0
    skipped_special = 0
    missing = 0
    out_of_range = 0

    with torch.no_grad():
        for token, vocab_id in token_to_ids.items():
            if token in special:
                skipped_special += 1
                continue
            token_id = int(vocab_id)
            if token_id < 0 or token_id >= int(embedding_weight.shape[0]):
                out_of_range += 1
                continue
            node_idx = addr_to_idx.get(str(token).strip().lower())
            if node_idx is None:
                missing += 1
                continue
            embedding_weight[token_id].copy_((embeddings[node_idx] * float(scale)).to(embedding_weight.dtype))
            matched += 1

    if matched < int(min_coverage):
        raise ValueError(f"GraphSAGE init coverage too small: matched {matched}, required {min_coverage}.")

    return {
        "enabled": True,
        "path": path,
        "sha256": file_sha256(path),
        "matched_tokens": matched,
        "total_vocab_tokens": len(token_to_ids),
        "skipped_special_tokens": skipped_special,
        "missing_address_tokens": missing,
        "out_of_range_vocab_ids": out_of_range,
        "graph_nodes": len(addr_to_idx),
        "embedding_dim": int(embeddings.shape[1]),
        "scale": float(scale),
    }
