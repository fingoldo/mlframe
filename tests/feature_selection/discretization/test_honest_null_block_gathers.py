"""``_njit_null_columns_block`` hands its kernel the fixed codes and the NaN flags of the block's columns gathered from the row-major matrices in one pass each; they are the per-column copies."""

from __future__ import annotations

import numpy as np

import mlframe.feature_selection.filters._honest_mdlp_null as hmn


def _spec_and_factors(n: int = 5000, seed: int = 0):
    """A spec over 6 raw columns (3 continuous, one with NaN rows) and a factors matrix of 9 columns (the raw ones' codes, 2 categorical, the target last)."""
    rng = np.random.default_rng(seed)
    m = 6
    raw = rng.standard_normal((n, m)).astype(np.float32)
    nan_mask = np.zeros((n, m), dtype=np.bool_)
    nan_mask[rng.random(n) < 0.05, 1] = True
    nan_mask[rng.random(n) < 0.02, 4] = True
    is_cont = np.array([True, True, False, True, False, False])
    y = rng.integers(0, 2, n).astype(np.int64)
    factors = rng.integers(0, 7, (n, 9)).astype(np.int8)
    factors[:, 8] = y
    q = np.tile(np.array([-0.5, 0.0, 0.5]), (m, 1))
    spec = {
        "raw": raw, "is_cont": is_cont, "nan_mask": nan_mask, "y_enc": y, "n_classes_total": 2, "min_split_size": 20, "max_depth": 4, "alpha": 0.05,
        "n_permutations": 10, "seed": 0, "q_fb": q, "q_fb_len": np.full(m, 3), "q_rf": q.copy(), "q_rf_len": np.full(m, 3), "method": "mdlp",
    }
    return spec, factors, np.full(9, 7, dtype=np.int64), y


def test_block_kernel_inputs_are_the_per_column_copies(monkeypatch):
    """The fixed codes (narrowed to the bin count's type) and the NaN flags the kernel receives equal the columns taken one by one, in the block's column order."""
    spec, factors, nbins, y = _spec_and_factors()
    cols = [7, 0, 2, 4, 6, 1, 3]  # unordered, continuous and fixed interleaved
    seen = {}

    def _capture(args, nan_cont):
        """Records the kernel inputs and returns zero null MI of the block's shape."""
        seen["fixed"], seen["nan_cont"], seen["raw"] = args[2], nan_cont, args[0]
        return np.zeros((2, len(cols))), np.zeros((2, len(cols)))

    monkeypatch.setattr(hmn, "_bycol_null_block", _capture)
    perm = np.stack([np.random.default_rng(b).permutation(y) for b in range(2)])
    hmn._njit_null_columns_block(spec, factors, nbins, 8, cols, 2, 0, label_blocks=[(perm, perm)])
    cont = [c for c in cols if c < 6 and spec["is_cont"][c]]
    fixed = [c for c in cols if not (c < 6 and spec["is_cont"][c])]
    want_fixed = np.stack([factors[:, c] for c in fixed], axis=1).astype(np.min_scalar_type(7))
    want_nan = np.stack([spec["nan_mask"][:, c] for c in cont], axis=1)
    assert seen["fixed"].dtype == want_fixed.dtype and seen["fixed"].flags.c_contiguous
    np.testing.assert_array_equal(seen["fixed"], want_fixed)
    assert seen["nan_cont"].dtype == np.bool_ and seen["nan_cont"].flags.c_contiguous
    np.testing.assert_array_equal(seen["nan_cont"], want_nan)
    np.testing.assert_array_equal(seen["raw"], np.stack([spec["raw"][:, c] for c in cont], axis=1))


def test_block_without_nan_mask_or_fixed_columns_keeps_the_placeholders(monkeypatch):
    """No NaN mask and only continuous columns: a zero mask of the block's width and a one-column zero code matrix, as before."""
    spec, factors, nbins, y = _spec_and_factors()
    spec["nan_mask"] = None
    cols = [0, 1, 3]
    seen = {}

    def _capture(args, nan_cont):
        """Records the kernel inputs."""
        seen["fixed"], seen["nan_cont"] = args[2], nan_cont
        return np.zeros((2, 3)), np.zeros((2, 3))

    monkeypatch.setattr(hmn, "_bycol_null_block", _capture)
    perm = np.stack([np.random.default_rng(b).permutation(y) for b in range(2)])
    hmn._njit_null_columns_block(spec, factors, nbins, 8, cols, 2, 0, label_blocks=[(perm, perm)])
    assert seen["nan_cont"].shape == (factors.shape[0], 3) and not seen["nan_cont"].any()
    assert seen["fixed"].shape == (factors.shape[0], 1) and not seen["fixed"].any()
