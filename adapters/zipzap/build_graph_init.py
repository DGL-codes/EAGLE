#!/usr/bin/env python3
# coding=utf-8
"""Build a ZipZap-compatible EAGLE graph-initialization artifact.

EAGLE's GraphSAGE teacher produces a flat 64-d vector per address. ZipZap's
frequency-aware embedding is bucketed and factorized, so this adapter converts
the teacher vectors into sparse bucket updates plus per-bucket factor tables.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import pickle as pkl
import sys

import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_FILE = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "..", "configs", "zipzap_embedding_config.json")
)


def load_graphsage_payload(path):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to read EAGLE GraphSAGE artifacts. "
            "Run this adapter in the same environment used for EAGLE graph training."
        ) from exc

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")

    if "embeddings" not in payload or "addr_to_idx" not in payload:
        raise ValueError(
            "GraphSAGE payload must contain 'embeddings' and 'addr_to_idx': {}".format(path)
        )

    embeddings = payload["embeddings"]
    if hasattr(embeddings, "detach"):
        embeddings = embeddings.detach().cpu().numpy()
    embeddings = np.asarray(embeddings, dtype=np.float32)
    addr_to_idx = {str(addr).lower(): int(idx) for addr, idx in payload["addr_to_idx"].items()}
    return embeddings, addr_to_idx


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    required = ["bucket_list", "factor_list", "hidden_size"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Missing config keys in {}: {}".format(path, ", ".join(missing)))

    bucket_list = [tuple(map(int, bucket)) for bucket in config["bucket_list"]]
    factor_list = [int(value) for value in config["factor_list"]]
    hidden_size = int(config["hidden_size"])
    if len(bucket_list) != len(factor_list):
        raise ValueError("bucket_list and factor_list must have the same length.")
    return bucket_list, factor_list, hidden_size


def find_bucket(vocab_id, bucket_list):
    for bucket_idx, (lower, upper) in enumerate(bucket_list):
        if lower <= vocab_id < upper:
            return bucket_idx, vocab_id - lower
    return None, None


def compute_low_rank_updates(teacher_matrix, factor_size, hidden_size, initializer_range, rng):
    rank = min(int(factor_size), int(hidden_size), int(teacher_matrix.shape[0]))
    factor_table = rng.normal(
        loc=0.0,
        scale=initializer_range,
        size=(factor_size, hidden_size),
    ).astype(np.float32)

    if rank <= 0:
        return np.zeros((teacher_matrix.shape[0], factor_size), dtype=np.float32), factor_table, 0

    teacher64 = teacher_matrix.astype(np.float64, copy=False)
    gram = np.matmul(teacher64.T, teacher64)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1][:rank]
    basis = eigenvectors[:, order].T.astype(np.float32)
    coefficients = np.matmul(teacher_matrix, basis.T).astype(np.float32)

    factor_table[:rank, :] = basis
    if rank < factor_size:
        padded = np.zeros((teacher_matrix.shape[0], factor_size), dtype=np.float32)
        padded[:, :rank] = coefficients
        coefficients = padded
    return coefficients, factor_table, rank


def build_artifact(args):
    bucket_list, factor_list, hidden_size = load_config(args.bert_config_file)
    initializer_range = float(args.initializer_range)
    embeddings, addr_to_idx = load_graphsage_payload(args.graphsage_init)

    if embeddings.ndim != 2:
        raise ValueError("GraphSAGE embeddings must be a 2-D matrix.")
    if int(embeddings.shape[1]) != hidden_size:
        raise ValueError(
            "GraphSAGE dim ({}) must match ZipZap hidden_size ({}).".format(
                embeddings.shape[1], hidden_size
            )
        )

    with open(args.vocab_file, "rb") as handle:
        vocab = pkl.load(handle)
    token_to_ids = getattr(vocab, "token_to_ids", None)
    if not isinstance(token_to_ids, dict) or not token_to_ids:
        raise ValueError("Vocab file does not expose a non-empty token_to_ids dict.")

    bucket_rows = [[] for _ in bucket_list]
    bucket_nodes = [[] for _ in bucket_list]
    graph_matched_tokens = 0
    graph_tokens_without_bucket = 0

    for token, vocab_id in token_to_ids.items():
        node_idx = addr_to_idx.get(str(token).lower())
        if node_idx is None:
            continue

        graph_matched_tokens += 1
        bucket_idx, row_idx = find_bucket(int(vocab_id), bucket_list)
        if bucket_idx is None:
            graph_tokens_without_bucket += 1
            continue

        bucket_rows[bucket_idx].append(int(row_idx))
        bucket_nodes[bucket_idx].append(int(node_idx))

    if graph_matched_tokens < int(args.min_covered_tokens):
        raise ValueError(
            "Graph init coverage is too small: matched {} tokens, required at least {}.".format(
                graph_matched_tokens, args.min_covered_tokens
            )
        )

    rng = np.random.RandomState(int(args.random_seed))
    arrays = {}
    bucket_stats = []
    total_assigned_rows = 0

    for bucket_idx, (lower, upper) in enumerate(bucket_list):
        rows = np.asarray(bucket_rows[bucket_idx], dtype=np.int64)
        nodes = np.asarray(bucket_nodes[bucket_idx], dtype=np.int64)
        factor_size = int(factor_list[bucket_idx])
        stat = {
            "bucket": bucket_idx,
            "lower": int(lower),
            "upper": int(upper),
            "rows": int(upper - lower),
            "factor_size": factor_size,
            "covered": int(rows.shape[0]),
        }

        if rows.shape[0] == 0:
            stat["mode"] = "empty"
            stat["rank"] = 0
            bucket_stats.append(stat)
            arrays["word_indices_{}".format(bucket_idx)] = rows
            arrays["word_values_{}".format(bucket_idx)] = np.zeros((0, factor_size), dtype=np.float32)
            continue

        teacher = embeddings[nodes].astype(np.float32, copy=False)
        if bucket_idx == 0:
            word_values = teacher
            stat["mode"] = "direct"
            stat["rank"] = int(hidden_size)
        else:
            word_values, factor_table, rank = compute_low_rank_updates(
                teacher,
                factor_size=factor_size,
                hidden_size=hidden_size,
                initializer_range=initializer_range,
                rng=rng,
            )
            arrays["factor_value_{}".format(bucket_idx)] = factor_table
            stat["mode"] = "low_rank_projection"
            stat["rank"] = int(rank)

        arrays["word_indices_{}".format(bucket_idx)] = rows
        arrays["word_values_{}".format(bucket_idx)] = word_values.astype(np.float32, copy=False)
        total_assigned_rows += int(rows.shape[0])
        bucket_stats.append(stat)

    meta = {
        "format": "zipzap_graph_init_npz_v1",
        "source": "eagle_graphsage",
        "graphsage_init": os.path.abspath(args.graphsage_init),
        "vocab_file": os.path.abspath(args.vocab_file),
        "bert_config_file": os.path.abspath(args.bert_config_file),
        "hidden_size": int(hidden_size),
        "num_buckets": len(bucket_list),
        "total_vocab_tokens": int(len(token_to_ids)),
        "graph_nodes": int(len(addr_to_idx)),
        "graph_matched_tokens": int(graph_matched_tokens),
        "graph_tokens_without_bucket": int(graph_tokens_without_bucket),
        "assigned_rows": int(total_assigned_rows),
        "bucket_stats": bucket_stats,
        "random_seed": int(args.random_seed),
        "initializer_range": initializer_range,
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if args.compressed:
        np.savez_compressed(output_path, **arrays)
    else:
        np.savez(output_path, **arrays)

    if args.summary_output:
        summary_path = os.path.abspath(args.summary_output)
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2, sort_keys=True)
            handle.write("\n")

    return output_path, meta


def main():
    parser = argparse.ArgumentParser(description="Build ZipZap graph-init artifact from EAGLE GraphSAGE embeddings.")
    parser.add_argument("--graphsage_init", required=True, help="EAGLE graphsage_embeddings_<bizdate>.pt")
    parser.add_argument("--vocab_file", required=True, help="ZipZap vocab pickle generated for this BIZDATE")
    parser.add_argument("--bert_config_file", default=DEFAULT_CONFIG_FILE, help="ZipZap config with bucket_list/factor_list")
    parser.add_argument("--output", required=True, help="Output .npz artifact consumed by run_pretrain.py")
    parser.add_argument("--summary_output", default="", help="Optional JSON summary path")
    parser.add_argument("--min_covered_tokens", type=int, default=1)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--compressed", action="store_true", help="Use compressed NPZ output")
    args = parser.parse_args()

    try:
        output_path, meta = build_artifact(args)
    except Exception as exc:
        print("Failed to build ZipZap graph init: {}".format(exc), file=sys.stderr)
        raise

    print("Saved ZipZap graph init to: {}".format(output_path), flush=True)
    print(
        "Graph init coverage: assigned_rows={assigned_rows:,}, matched_tokens={graph_matched_tokens:,}, "
        "without_bucket={graph_tokens_without_bucket:,}, vocab_tokens={total_vocab_tokens:,}".format(**meta),
        flush=True,
    )
    for stat in meta["bucket_stats"]:
        print(
            "  bucket {bucket}: mode={mode}, covered={covered:,}, factor_size={factor_size}, rank={rank}".format(
                **stat
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
