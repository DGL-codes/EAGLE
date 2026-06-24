"""TensorFlow runtime hook for ZipZap graph-initialization artifacts."""

from __future__ import annotations

import json
import os

import numpy as np


def _npz_string(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value)


def build_graph_init_op(graph_init_npz, embedding_table_list, factorize_table_list, tf):
    """Build TensorFlow assignment ops for ``zipzap_graph_init_npz_v1`` artifacts.

    Insert this after ZipZap constructs its embedding and factor tables, and run
    the returned assign op immediately after global variable initialization and
    before pretraining starts.
    """
    if not graph_init_npz:
        return None, None
    if not os.path.exists(graph_init_npz):
        raise ValueError(f"graph_init_npz does not exist: {graph_init_npz}")

    payload = np.load(graph_init_npz, allow_pickle=False)
    if "meta_json" not in payload:
        raise ValueError(f"graph_init_npz is missing meta_json: {graph_init_npz}")
    meta = json.loads(_npz_string(payload["meta_json"]))
    if meta.get("format") != "zipzap_graph_init_npz_v1":
        raise ValueError(f"Unsupported graph_init_npz format: {meta.get('format')}")

    expected_buckets = len(embedding_table_list)
    if int(meta.get("num_buckets", -1)) != expected_buckets:
        raise ValueError(
            "graph_init_npz bucket count mismatch: "
            f"artifact={meta.get('num_buckets')} model={expected_buckets}"
        )

    assign_ops = []
    assigned_rows = 0
    assigned_factors = 0

    for bucket_idx, embedding_table in enumerate(embedding_table_list):
        index_key = f"word_indices_{bucket_idx}"
        value_key = f"word_values_{bucket_idx}"
        if index_key in payload and value_key in payload:
            indices = np.asarray(payload[index_key], dtype=np.int32)
            values = np.asarray(payload[value_key], dtype=np.float32)
            if indices.shape[0] != values.shape[0]:
                raise ValueError(
                    f"graph_init_npz row/value mismatch for bucket {bucket_idx}: "
                    f"{indices.shape[0]} vs {values.shape[0]}"
                )
            if values.shape[0] > 0:
                table_shape = embedding_table.shape.as_list()
                if values.shape[1] != table_shape[1]:
                    raise ValueError(
                        f"graph_init_npz word dim mismatch for bucket {bucket_idx}: "
                        f"artifact={values.shape[1]} model={table_shape[1]}"
                    )
                if indices.min() < 0 or indices.max() >= table_shape[0]:
                    raise ValueError(f"graph_init_npz word index out of range for bucket {bucket_idx}.")
                assign_ops.append(tf.scatter_update(embedding_table, indices, values))
                assigned_rows += int(values.shape[0])

        factor_key = f"factor_value_{bucket_idx}"
        if factor_key in payload:
            factor_value = np.asarray(payload[factor_key], dtype=np.float32)
            factor_shape = factorize_table_list[bucket_idx].shape.as_list()
            if list(factor_value.shape) != list(factor_shape):
                raise ValueError(
                    f"graph_init_npz factor shape mismatch for bucket {bucket_idx}: "
                    f"artifact={list(factor_value.shape)} model={factor_shape}"
                )
            assign_ops.append(tf.assign(factorize_table_list[bucket_idx], factor_value))
            assigned_factors += 1

    if not assign_ops:
        raise ValueError(f"graph_init_npz contains no assignable values: {graph_init_npz}")

    meta["assigned_rows_runtime"] = assigned_rows
    meta["assigned_factor_tables_runtime"] = assigned_factors
    return tf.group(*assign_ops, name="zipzap_graph_init_assign"), meta

