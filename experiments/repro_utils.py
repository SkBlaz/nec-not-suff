from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def set_reproducible(seed: int, deterministic: bool = True) -> dict[str, Any]:
    if torch is None:
        raise ImportError("set_reproducible requires PyTorch")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        "seed": int(seed),
        "deterministic_algorithms": bool(deterministic),
        "tf32": False,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def safe_gap_close(ppl_unif: float, ppl_prop: float, ppl_full: float,
                   min_denominator: float = 1e-3) -> tuple[float, str]:
    denom = float(ppl_unif) - float(ppl_full)
    numer = float(ppl_unif) - float(ppl_prop)
    if not np.isfinite([denom, numer]).all():
        return float("nan"), "nonfinite"
    if denom <= min_denominator:
        return float("nan"), "degenerate_or_negative_denominator"
    return float(numer / denom), "ok"


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value
