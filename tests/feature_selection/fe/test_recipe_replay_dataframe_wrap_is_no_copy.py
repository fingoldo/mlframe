"""The recipe-replay entry wraps the caller's ndarray in a DataFrame without copying it (pandas 3 copies by default; ``copy=False`` shares the buffer)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_validate_transform import _recipe_replay_frame


class _Est:
    """The one attribute the wrap reads."""

    feature_names_in_ = ["a", "b", "c"]


def test_recipe_replay_frame_shares_the_callers_buffer():
    """The replay frame is a read-only view of the input array: shared memory, and a write to the frame cannot change the caller's array."""
    a = np.arange(15, dtype=np.float32).reshape(5, 3)
    frame = _recipe_replay_frame(_Est(), a)
    assert list(frame.columns) == ["a", "b", "c"]
    assert np.shares_memory(a, frame.to_numpy())
    with pytest.raises(ValueError):
        frame.iloc[0, 0] = 99.0
    assert a[0, 0] == 0.0 and a.flags.writeable
