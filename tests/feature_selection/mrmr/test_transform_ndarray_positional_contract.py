"""``MRMR.transform`` of a plain ndarray is POSITIONAL: the columns are read in the order of ``feature_names_in_`` of the fit, and nothing can check the order of an array that has no names (tracker AUD23-10).

The contract the tests pin: an array with the fit-time column order gives the frame's result; a wrong width is an error; a permuted array is NOT detected (the same positions are selected, so the output differs from the frame's), which is why the docstring tells the caller to keep the order.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters.mrmr import MRMR


def _fit():
    """A small selector fit on a frame whose signal sits in two of four columns."""
    rng = np.random.default_rng(0)
    n = 800
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n), "c": rng.standard_normal(n), "d": rng.standard_normal(n)})
    y = (X["a"] + X["c"] + 0.2 * rng.standard_normal(n) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, random_seed=0, fe_max_steps=0).fit(X, y)
    return sel, X


def test_an_array_in_the_fit_order_gives_the_frame_result():
    """The positional read equals the named read when the order is the fit's."""
    sel, X = _fit()
    np.testing.assert_allclose(np.asarray(sel.transform(X.to_numpy()), dtype=float), np.asarray(sel.transform(X), dtype=float))


def test_a_wrong_width_is_an_error():
    """The one thing an array can be checked for is its width."""
    sel, X = _fit()
    with pytest.raises(ValueError, match="expecting 4 features"):
        sel.transform(X.to_numpy()[:, :3])


def test_a_permuted_array_is_not_detected_and_reads_the_same_positions():
    """No names, no check: swapping the selected column with a noise column changes the output silently (the contract the docstring states)."""
    sel, X = _fit()
    arr = X.to_numpy().copy()
    permuted = arr[:, [3, 1, 2, 0]]  # a <-> d
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out_ref = np.asarray(sel.transform(arr), dtype=float)
        out_perm = np.asarray(sel.transform(permuted), dtype=float)
    assert out_ref.shape == out_perm.shape and not np.allclose(out_ref, out_perm)
