"""CUDA-batched permutation importance for a torch.nn.Module, carved out of _feature_importances.py (1k-LOC budget).

``mlframe.training._feature_importances`` re-exports every name here, so existing imports and monkeypatch targets keep working.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Permutation-importance fallback caps (see _feature_importances for the rationale); re-exported there under the same names.
_PERM_FI_MAX_SAMPLES: int = 5000
_PERM_FI_N_REPEATS: int = 3
_PERM_FI_RANDOM_STATE: int = 0


def _restore_net(net, orig_device, orig_training, torch) -> None:
    """Move ``net`` back to its original device / train-eval mode and free the CUDA cache (non-fatal)."""
    try:
        net.to(orig_device)
        net.train(orig_training)
        torch.cuda.empty_cache()
    except Exception as e:  # nosec B110 - logged, non-fatal by design
        logger.warning("cuda-batched FI: restoring the net to its original device/mode failed: %r", e)


def _coerce_xy_arrays(X, y, max_samples: int, random_state: int):
    """Return ``(X_arr, y_arr)`` as ndarrays capped at ``max_samples`` rows, or None when the inputs are unusable."""
    try:
        X_arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
        y_arr = y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)
    except Exception as exc:
        logger.warning("cuda-batched FI: X/y coercion to ndarray failed; falling back: %r", exc, exc_info=True)
        return None
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0]:
        return None
    n = X_arr.shape[0]
    if n > max_samples:
        idx_sub = np.random.default_rng(random_state).choice(n, size=max_samples, replace=False)
        X_arr = X_arr[idx_sub]
        y_arr = y_arr[idx_sub]
    return X_arr, y_arr


def _batched_permutation_scores(net, X_t, y_arr, rng, torch, n_repeats: int, chunk_size: int, baseline_score: float):
    """Chunked on-device column permutation; returns ``(importances, importances_std)`` per feature."""
    from mlframe.metrics.core import fast_r2_score

    n, n_features = X_t.shape
    device = X_t.device
    importances = np.zeros(n_features, dtype=np.float64)
    importances_std = np.zeros(n_features, dtype=np.float64)
    with torch.no_grad():
        for chunk_start in range(0, n_features, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_features)
            k = chunk_end - chunk_start
            batched = X_t.repeat(k * n_repeats, 1)
            for slot, j in enumerate(range(chunk_start, chunk_end)):
                for r in range(n_repeats):
                    offset = (slot * n_repeats + r) * n
                    perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=device)
                    batched[offset : offset + n, j] = X_t[perm, j]
            preds = net(batched).reshape(-1).cpu().numpy().astype(np.float64)
            for slot, j in enumerate(range(chunk_start, chunk_end)):
                scores = np.empty(n_repeats, dtype=np.float64)
                for r in range(n_repeats):
                    offset = (slot * n_repeats + r) * n
                    scores[r] = fast_r2_score(y_arr, preds[offset : offset + n])
                importances[j] = baseline_score - scores.mean()
                # baseline_score is constant, so the per-repeat importance dispersion is just std(scores).
                importances_std[j] = float(scores.std())
    return importances, importances_std


def _cuda_batched_permutation_importance(
    net,
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    *,
    n_repeats: int = _PERM_FI_N_REPEATS,
    max_samples: int = _PERM_FI_MAX_SAMPLES,
    chunk_size: int = 16,
    random_state: int = _PERM_FI_RANDOM_STATE,
    return_std: bool = False,
) -> Optional[np.ndarray] | Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """GPU-batched permutation importance for a torch.nn.Module.

    Strategy: ship X to CUDA once, then for each (feature, repeat)
    permute column j ON DEVICE, predict on the full chunked batch in
    one forward pass, decode scores. Bench wins 2-4x over the
    threading-backend permutation when n_features >= 50 and n_repeats
    >= 2 (warmup amortisation).

    Constraints / when to skip:
    - Requires the net to accept the raw feature tensor (skips models
      with non-torch preprocessing in front).
    - Loses on tiny n_features / n_repeats (warmup not amortised).
    - Returns None on any error so callers fall back to the CPU path.

    bench-attempt-rejected (2026-05-26, profiling/bench_cuda_perm_-
    variants.py on GTX 1050 Ti / 4GB): tried three optimisations on
    top of this kernel, none reliably beat current. Speedups vs
    current across 6 scenarios:
      V2 (torch.randperm on device, no CPU rng + H2D for indices):
         0.65-1.26x; lost in 4/6. Launching one randperm kernel per
         (feature, repeat) has more overhead than the ~40 KB H2D
         the optimisation was meant to avoid.
      V3 (adaptive chunk_size from torch.cuda.mem_get_info):
         0.89-1.11x; lost or tied in 5/6. On a 4 GB GPU the adaptive
         number ends up close to 16 anyway; bigger chunks (capped 64)
         buy almost nothing.
      V4 (gather: stack k*n_repeats permutations as one matrix and
         write columns via fancy indexing): 0.63-1.29x; mixed.
         Wins biggest on the moderate-n_repeats / moderate-n_features
         band, regresses elsewhere because the per-slot ``arange``
         allocation overhead exceeds the gather-vs-write win at
         high n_repeats.
      V5 (V2 + V3 + V4 combined): also mixed -- the three
         optimisations do not stack.
    Conclusion: current ``chunk_size=16`` + CPU rng + per-(feature,
    repeat) write is the best simple implementation on the bench
    GPU. Re-bench on different hardware before re-attempting.
    """
    _fail = (lambda: (None, None)) if return_std else (lambda: None)
    try:
        import torch
    except ImportError as e:
        logger.debug("torch import failed: %s", e)
        return _fail()
    if not torch.cuda.is_available():
        return _fail()
    arrays = _coerce_xy_arrays(X, y, max_samples, random_state)
    if arrays is None:
        return _fail()
    X_arr, y_arr = arrays
    rng = np.random.default_rng(random_state)
    device = torch.device("cuda")
    # Remember the caller's device and train/eval mode so they are restored, not forced to cpu/eval (26-F26 / 27-F26).
    _orig_device = next(net.parameters()).device
    _orig_training = net.training
    try:
        net = net.to(device)
        net.eval()
        X_t = torch.as_tensor(np.ascontiguousarray(X_arr), dtype=torch.float32, device=device)
        with torch.no_grad():
            baseline_pred = net(X_t).reshape(-1).cpu().numpy().astype(np.float64)
    except Exception as exc:
        logger.warning("cuda-batched FI setup failed (%s); falling back.", exc)
        # The setup block moved the caller's net to the GPU / eval mode; undo that before the CPU fallback reuses the same object (audit 40-F9).
        _restore_net(net, _orig_device, _orig_training, torch)
        return _fail()
    from mlframe.metrics.core import fast_r2_score

    baseline_score = float(fast_r2_score(y_arr, baseline_pred))
    try:
        importances, importances_std = _batched_permutation_scores(net, X_t, y_arr, rng, torch, n_repeats, chunk_size, baseline_score)
    except Exception as exc:
        logger.warning("cuda-batched FI inner loop failed (%s); falling back.", exc)
        return _fail()
    finally:
        _restore_net(net, _orig_device, _orig_training, torch)
    if return_std:
        return importances, importances_std
    return np.asarray(importances)
