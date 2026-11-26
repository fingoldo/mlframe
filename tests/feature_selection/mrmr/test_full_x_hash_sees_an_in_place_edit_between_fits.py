"""AUD23-01: the single-slot memo of the full-X digest is keyed on ``id(X)`` and a 1024-row sample; an in-place edit of an unsampled cell between two fits of the same frame must give a new digest, or the second fit replays the first fit's ``support_``."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fingerprints import _full_x_content_hash


def _frame(n=5000):
    """A frame taller than the 1024-row strided sample."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.standard_normal((n, 4)), columns=list("abcd"))


def _unsampled_row(n):
    """A row index the strided signature does not read (strides of about n / 1024)."""
    return 1  # the stride starts at 0 and is larger than 1 for n = 5000


def test_a_fresh_call_after_an_in_place_edit_of_an_unsampled_cell_returns_a_new_digest():
    """The memo may serve the same-fit second call, but the first call of the next fit passes ``fresh=True`` and re-hashes."""
    X = _frame()
    before = _full_x_content_hash(X, fresh=True)
    assert _full_x_content_hash(X) == before  # the second call of one fit: served from the memo
    X.iloc[_unsampled_row(len(X)), 2] = 99.0
    assert _full_x_content_hash(X, fresh=True) != before


def test_the_memo_still_serves_the_second_call_of_the_same_fit():
    """No re-hash on the unchanged frame: the second call returns the digest of the first."""
    X = _frame()
    first = _full_x_content_hash(X, fresh=True)
    assert _full_x_content_hash(X) == first


def test_the_numpy_path_has_the_same_guarantee():
    """A plain ndarray: the first call of a fit is fresh, an in-place edit changes the digest."""
    arr = np.random.default_rng(1).standard_normal((5000, 3)).astype(np.float32)
    before = _full_x_content_hash(arr, fresh=True)
    arr[1, 1] += 5.0
    assert _full_x_content_hash(arr, fresh=True) != before
