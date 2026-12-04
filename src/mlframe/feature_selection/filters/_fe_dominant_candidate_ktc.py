"""Kernel-tuning entry of ``_fe_dominant_candidate._entropy_and_bias`` (the entropy of the target codes and the bias of the plug-in MI, in nats): host bincount against the fused device
twin, swept in every placement. The key is the code count; the dominant-candidate screen calls it through ``entropy_and_bias_auto``."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ._fe_dominant_candidate_twin_gpu import entropy_and_bias_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_LEVELS = 64


def _host(codes):
    """The host ``(H, bias)`` of the codes as a 2-element array."""
    from ._fe_dominant_candidate import _entropy_and_bias

    return np.asarray(_entropy_and_bias(np.ascontiguousarray(codes, dtype=np.int64)))


def _dev(codes):
    """The device ``(H, bias)`` as a 2-element array, None without a device."""
    from ._fe_dominant_candidate import _N_BINS

    out = _dev_fn(codes, _N_BINS)
    return None if out is None else np.asarray(out)


def _sweep_inputs(dims: dict) -> tuple:
    """Skewed integer codes over ``_SWEEP_LEVELS`` levels (fixed seed)."""
    rng = np.random.default_rng(0)
    return (np.minimum(rng.geometric(0.08, int(dims["n_samples"])) - 1, _SWEEP_LEVELS - 1).astype(np.int64),)


_SPEC, _auto = column_entry(__name__, "entropy_and_bias_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def entropy_and_bias_auto(codes: np.ndarray) -> Tuple[float, float]:
    """``(H(y), bias)`` of the non-negative target codes on the side the cache picks for the code count."""
    if not np.size(codes):
        from ._fe_dominant_candidate import _entropy_and_bias

        return _entropy_and_bias(codes)
    h, bias = _auto(codes)
    return float(h), float(bias)


__all__ = ["_SPEC", "_SWEEP_ROWS", "entropy_and_bias_auto"]
