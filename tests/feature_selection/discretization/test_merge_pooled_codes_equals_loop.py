"""``_merge_pooled_codes`` (tiled transposes) equals the plain column-by-column merge, in the frame's column order, for int8 and int16 codes."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.discretization._discretization_dataset import _merge_pooled_codes


def _reference(data, rest_cols, pooled, all_cols, n_rows, out_dtype):
    """The historical loop: one strided column write per column."""
    out = np.empty((n_rows, len(all_cols)), dtype=out_dtype)
    at = {c: j for j, c in enumerate(rest_cols)}
    for j, c in enumerate(all_cols):
        out[:, j] = pooled[c][1] if c in pooled else data[:, at[c]]
    return out


@pytest.mark.parametrize("dtype", [np.int8, np.int16])
def test_merge_equals_column_loop(dtype):
    """Pooled and data columns interleaved in the frame's order give the loop's matrix."""
    rng = np.random.default_rng(0)
    n = 5000
    all_cols = [f"c{j}" for j in range(70)]
    pooled_names = set(rng.choice(all_cols, 25, replace=False).tolist())
    rest_cols = [c for c in all_cols if c not in pooled_names]
    data = rng.integers(0, 40, (n, len(rest_cols))).astype(dtype)
    pooled = {c: (np.arange(1, 20, dtype=np.float64), rng.integers(0, 20, n).astype(np.int8)) for c in pooled_names}
    got = _merge_pooled_codes(data, rest_cols, pooled, all_cols, n, np.int16)
    ref = _reference(data, rest_cols, pooled, all_cols, n, got.dtype)
    assert got.flags.c_contiguous and np.array_equal(got, ref)


def test_merge_all_pooled_columns():
    """A frame made only of pooled columns (no data block)."""
    rng = np.random.default_rng(1)
    n = 3000
    all_cols = [f"p{j}" for j in range(20)]
    pooled = {c: (np.arange(1, 10, dtype=np.float64), rng.integers(0, 10, n).astype(np.int8)) for c in all_cols}
    got = _merge_pooled_codes(None, [], pooled, all_cols, n, np.int16)
    assert np.array_equal(got, np.stack([pooled[c][1] for c in all_cols], axis=1))
