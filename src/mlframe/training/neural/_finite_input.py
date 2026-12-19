"""Input guard shared by the neural regressors: a NaN or inf cell is refused, not silently passed to the network."""

from __future__ import annotations

import functools
from typing import Any, Callable, TypeVar

import numpy as np
from mlframe._finite import all_finite
import torch

_F = TypeVar("_F", bound=Callable[..., Any])


def _refuse_nonfinite(X, owner: str) -> np.ndarray:
    """``X`` as float32, refusing NaN or inf: the network does not mask missing values, so one cell poisons the loss and every prediction (audit 40-F21)."""
    arr = np.asarray(X, dtype=np.float32)
    if not all_finite(arr):
        raise ValueError(f"{owner}: X contains NaN or inf; impute upstream (the network does not mask missing values).")
    return arr


def _refuse_nonfinite_y(y, owner: str) -> np.ndarray:
    """``y`` as a flat float32 vector, refusing NaN or inf: one non-finite target makes the MSE, every weight and every prediction NaN."""
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if not all_finite(arr):
        raise ValueError(f"{owner}: y contains NaN or inf; drop or impute those rows first.")
    return arr


def _preserve_torch_rng(fn: _F) -> _F:
    """Decorate a ``fit`` that calls ``torch.manual_seed`` so the caller's global torch RNG state (CPU and CUDA) is restored on exit."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        """Run ``fn`` and restore the torch RNG state saved before it."""
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            return fn(*args, **kwargs)
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    return wrapper  # type: ignore[return-value]  # functools.wraps keeps the signature
