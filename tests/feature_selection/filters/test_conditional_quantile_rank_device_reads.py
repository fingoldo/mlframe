"""The device conditional rank returns the per-bin sorted values and ranks of the plain definition, with the code range taken from the host input (audit 2026-11-20-perf F-F06)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._conditional_quantile_rank_gpu import conditional_quantile_rank_device_with_bins


def test_ranks_and_sorted_bins_match_the_definition_with_gaps_and_nonfinite_rows():
    """Bin ids with a gap (no row in bin 3), a non-zero minimum and non-finite values: rank = share of the bin's finite values <= x, NaN for a non-finite row, one sorted array per id from 0 to the maximum."""
    rng = np.random.default_rng(1)
    n = 600
    bins = rng.choice([1, 2, 4, 5], size=n)
    x = rng.normal(size=n)
    x[::50] = np.nan
    x[7] = np.inf
    ranks, sorted_bins = conditional_quantile_rank_device_with_bins(x, bins)
    assert len(sorted_bins) == 6
    for c in range(6):
        vals = np.sort(x[(bins == c) & np.isfinite(x)])
        np.testing.assert_array_equal(sorted_bins[c], vals)
    for i in range(n):
        if not np.isfinite(x[i]):
            assert np.isnan(ranks[i])
        else:
            vals = np.sort(x[(bins == bins[i]) & np.isfinite(x)])
            assert ranks[i] == pytest.approx(np.searchsorted(vals, x[i], side="right") / vals.size)


def test_a_float32_out_dtype_is_cast_on_the_device_and_equals_the_cast_of_the_double_ranks(monkeypatch):
    """The ranks come back as float32 (a float32 read of the rank vector) and equal the double ranks cast to float32; the sorted bins are unchanged."""
    rng = np.random.default_rng(2)
    n = 900
    bins = rng.integers(0, 5, n)
    x = rng.normal(size=n).astype(np.float32)
    x[::40] = np.nan
    wide, wide_bins = conditional_quantile_rank_device_with_bins(x, bins)
    seen = []
    real = cp.asnumpy

    def spy(a, *args, **kw):
        """Record the size and dtype of every device-to-host read, then read."""
        seen.append((int(a.size), str(a.dtype)))
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asnumpy", spy)
    narrow, narrow_bins = conditional_quantile_rank_device_with_bins(x, bins, np.float32)
    assert narrow.dtype == np.float32
    assert (n, "float32") in seen and (n, "float64") not in seen
    np.testing.assert_array_equal(narrow, wide.astype(np.float32))
    assert all(np.array_equal(a, b) for a, b in zip(narrow_bins, wide_bins))
