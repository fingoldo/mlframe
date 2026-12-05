"""Kernel-tuning entry of the MDLP permutation null (``_permutation_null_gain_njit``: the best-split gain of ``n_permutations`` label shuffles): the parallel host kernel against the device
twin ``permutation_null_gain_dev``, swept in every placement of the data. The key is the number of rows of the sorted column; the sweep uses a two-class label with a weak signal, 64
permutations and a minimum split of 5 rows."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._mdlp_validated_split_twin_gpu import permutation_null_gain_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [2_000, 20_000, 200_000, 1_000_000]
_PERMUTATIONS = 64
_MIN_SPLIT = 5
_SEED = 7


def _host(x_sorted, y_compact, n_classes, min_split_size, n_permutations, seed):
    """The host null gains."""
    from ._mdlp_validated_split import _permutation_null_gain_njit

    return _permutation_null_gain_njit(np.ascontiguousarray(x_sorted), np.ascontiguousarray(y_compact, dtype=np.int32), int(n_classes), int(min_split_size), int(n_permutations), int(seed))


def _dev(x_sorted, y_compact, n_classes, min_split_size, n_permutations, seed):
    """The device null gains (None without a usable device)."""
    return _dev_fn(np.asarray(x_sorted), np.asarray(y_compact), int(n_classes), int(min_split_size), int(n_permutations), int(seed))


def _sweep_inputs(dims: dict) -> tuple:
    """A sorted normal column with a two-class label that follows the column weakly (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    x = np.sort(rng.standard_normal(n))
    y = (rng.random(n) < 0.5 + 0.1 * np.tanh(x)).astype(np.int32)
    return x, y, 2, _MIN_SPLIT, _PERMUTATIONS, _SEED


_SPEC, _auto = column_entry(__name__, "mdlp_permutation_null_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def permutation_null_gain_auto(x_sorted: np.ndarray, y_compact: np.ndarray, n_classes: int, min_split_size: int, n_permutations: int, seed: int) -> np.ndarray:
    """The null gains of the MDLP permutation test on the side the cache picks for the row count of the column."""
    return np.asarray(_auto(x_sorted, y_compact, n_classes, min_split_size, n_permutations, seed))
