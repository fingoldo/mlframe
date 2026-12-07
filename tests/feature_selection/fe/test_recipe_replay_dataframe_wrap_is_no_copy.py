"""``pd.DataFrame(ndarray, columns=...)`` at the recipe-replay entry wraps the caller's array without copying it (the ``copy-ok`` mark of ``_mrmr_validate_transform``)."""

import numpy as np
import pandas as pd


def test_dataframe_wrap_of_a_2d_ndarray_shares_memory():
    """A pandas version that starts copying ndarrays by default would make the ``copy-ok`` annotation wrong: this test fails first."""
    a = np.zeros((5, 3), dtype=np.float32)
    frame = pd.DataFrame(a, columns=["a", "b", "c"])
    assert np.shares_memory(a, frame.to_numpy())
