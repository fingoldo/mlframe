"""The full-content frame hash is the same digest whether the float columns are strided views of one matrix (hashed through tiled-transpose blocks) or separate arrays."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _mrmr_fingerprints as fp


def _frames(n=5000, k=70, seed=0):
    """The same data as one 2-D array (strided columns) and as separate contiguous columns, with a category and an int column added to both."""
    m = np.random.default_rng(seed).standard_normal((n, k)).astype(np.float32)
    names = [f"c{j}" for j in range(k)]
    one = pd.DataFrame(m, columns=names, copy=False)
    sep = pd.DataFrame({c: np.ascontiguousarray(m[:, j]) for j, c in enumerate(names)})
    for f in (one, sep):
        f["cat"] = pd.Categorical(np.arange(n) % 5)
        f["i"] = np.arange(n, dtype=np.int64)
    return one, sep


def test_digest_equal_for_strided_and_separate_columns():
    """Same data, different memory layout: the digest is one value."""
    one, sep = _frames()
    a = fp._full_named_frame_hash(one, None, fresh=True)
    b = fp._full_named_frame_hash(sep, None, fresh=True)
    assert a and a == b


def test_digest_changes_with_a_value():
    """One changed cell of a strided column changes the digest."""
    one, _sep = _frames()
    a = fp._full_named_frame_hash(one, None, fresh=True)
    one.iloc[123, 5] = one.iloc[123, 5] + 1.0
    assert fp._full_named_frame_hash(one, None, fresh=True) != a
