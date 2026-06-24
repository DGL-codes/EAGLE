#!/usr/bin/env python3
"""Determinism helpers for EAGLE GraphSAGE stages."""

from __future__ import annotations

import os
import random


_TRUE_VALUES = {"1", "true", "t", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "f", "no", "n", "off"}


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in _TRUE_VALUES


if env_flag("GRAPH_SAGE_DETERMINISTIC_TRAINING", True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


import numpy as np
import torch


def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError(f"Expected boolean value, got {value!r}")


def configure_graphsage_determinism(
    seed: int,
    enabled: bool = True,
    warn_only: bool = False,
    stage_name: str = "graphsage",
) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if not enabled:
        print(f"[{stage_name}] seed fixed to {seed}; strict determinism disabled.", flush=True)
        return

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    try:
        torch.use_deterministic_algorithms(True, warn_only=bool(warn_only))
    except TypeError:
        torch.use_deterministic_algorithms(True)

    torch_threads = int(os.environ.get("GRAPH_SAGE_TORCH_NUM_THREADS", "1"))
    torch_interop_threads = int(os.environ.get("GRAPH_SAGE_TORCH_INTEROP_THREADS", "1"))
    try:
        torch.set_num_threads(torch_threads)
    except RuntimeError as exc:
        print(f"[{stage_name}] could not set torch num threads: {exc}", flush=True)
    try:
        torch.set_num_interop_threads(torch_interop_threads)
    except RuntimeError as exc:
        print(f"[{stage_name}] could not set torch interop threads: {exc}", flush=True)

    print(
        f"[{stage_name}] deterministic training enabled: seed={seed}, "
        f"warn_only={bool(warn_only)}, cublas_workspace={os.environ.get('CUBLAS_WORKSPACE_CONFIG', '')}, "
        f"torch_threads={torch.get_num_threads()}",
        flush=True,
    )
