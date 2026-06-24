"""Minimal EAGLE -> IGT4ETH token-initialization adapter."""

from __future__ import annotations

try:
    from adapters.bert4eth.graphsage_token_init import apply_graphsage_token_init
except ModuleNotFoundError:
    from ..bert4eth.graphsage_token_init import apply_graphsage_token_init


def apply_to_igt4eth_model(model, vocab, graphsage_init: str, min_coverage: int = 1, scale: float = 1.0) -> dict:
    """Initialize ``model.embedding.token_embed`` from an EAGLE GraphSAGE artifact."""
    return apply_graphsage_token_init(
        embedding_weight=model.embedding.token_embed.weight.data,
        token_to_ids=vocab.token_to_ids,
        graphsage_init=graphsage_init,
        special_tokens=getattr(vocab, "special_tokens", []),
        min_coverage=min_coverage,
        scale=scale,
    )
