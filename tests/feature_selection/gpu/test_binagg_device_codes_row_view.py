"""The device out-of-fold candidates hand out each candidate's codes as a row view of the cached chunk codes (no copy), with the values of a fresh binning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


def test_codes_are_row_views_of_the_cached_chunk():
    """Two asks for one candidate share memory with the cached chunk, and the values equal those of an independent source's binning."""
    from mlframe.feature_selection.filters._binned_numeric_agg_cands import DeviceOofCandidates
    from mlframe.feature_selection.filters._binned_numeric_agg_fe import fit_binned_numeric_agg

    rng = np.random.default_rng(21)
    n = 3000
    g0 = rng.integers(0, 6, n).astype(float)
    g1 = rng.integers(0, 4, n).astype(float)
    a0 = g0 * 2.0 + rng.standard_normal(n)
    X = pd.DataFrame({"g0": g0, "g1": g1, "a0": a0})
    y = a0 + g1 + 0.1 * rng.standard_normal(n)
    _feat, raw = fit_binned_numeric_agg(X, y, group_num_cols=["g0", "g1"], agg_num_cols=["a0"], stats=("mean",))
    names = list(raw)
    assert names
    cands = DeviceOofCandidates.create(X, raw, names, 5, 13)
    fresh = DeviceOofCandidates.create(X, raw, names, 5, 13)
    assert cands is not None and fresh is not None
    for nm in names:
        a = cands.codes(nm, 10)
        b = cands.codes(nm, 10)
        assert a.data.ptr == b.data.ptr, "the second ask must read the same cached row"
        block = next(iter(cands._codes_by_chunk.values()))
        assert block.data.ptr <= a.data.ptr < block.data.ptr + block.nbytes, "the codes are a view into the cached chunk"
        np.testing.assert_array_equal(a.get(), fresh.codes(nm, 10).get())
