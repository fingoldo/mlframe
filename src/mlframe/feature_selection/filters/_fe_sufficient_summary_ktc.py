"""Kernel-tuning entry of ``_fe_sufficient_summary._shannon_entropy_nats`` (the plug-in Shannon entropy in nats of an integer-coded array): host bincount against the device twin, swept in
every placement. The key is the code count; the sufficiency test calls it through ``shannon_entropy_nats_auto``."""

from __future__ import annotations

import numpy as np

from ._fe_sufficient_summary_twin_gpu import shannon_entropy_nats_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_LEVELS = 32


def _host(codes, nbins_hint=0):
    """The host entropy (nats) of the codes as a 1-element array."""
    from ._fe_sufficient_summary import _shannon_entropy_nats

    return np.asarray([_shannon_entropy_nats(codes, int(nbins_hint))])


def _dev(codes, nbins_hint=0):
    """The device entropy (nats) of the codes as a 1-element array."""
    return np.asarray([_dev_fn(codes, int(nbins_hint))])


def _sweep_inputs(dims: dict) -> tuple:
    """Skewed integer codes over ``_SWEEP_LEVELS`` levels and a zero bin hint (fixed seed)."""
    rng = np.random.default_rng(0)
    return np.minimum(rng.geometric(0.15, int(dims["n_samples"])) - 1, _SWEEP_LEVELS - 1).astype(np.int64), 0


_SPEC, _auto = column_entry(__name__, "shannon_entropy_nats_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def shannon_entropy_nats_auto(codes: np.ndarray, nbins_hint: int = 0) -> float:
    """Plug-in Shannon entropy (nats) of integer codes on the side the cache picks for the code count."""
    if np.ndim(codes) != 1 or not np.size(codes):
        return float(_host(codes, nbins_hint)[0])
    return float(_auto(codes, int(nbins_hint))[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "shannon_entropy_nats_auto"]
