"""``canonicalise_dtype`` memoises the canonical form of each numpy dtype; the memoised and the computed forms agree for every dtype kind a frame carries."""

import numpy as np
import pandas as pd

from mlframe import _dtype_canon as D


def test_the_memoised_form_equals_the_computed_one():
    """Numpy dtypes (memoised on first use, served from the memo after) and extension dtypes (computed each time) give the unmemoised form."""
    frame = pd.DataFrame(
        {
            "a": np.zeros(3, np.float32),
            "u": np.zeros(3, np.uint16),
            "g": np.zeros(3, bool),
            "t": pd.to_datetime(["2020-01-01"] * 3),
            "b": pd.Categorical(["x", "y", "x"]),
            "e": pd.array([1, None, 2], dtype="Int64"),
            "f": pd.Series(["a", "b", None], dtype="string"),
        }
    )
    D._numpy_canonical.cache_clear()
    dtypes = list(frame.dtypes) * 2
    assert len(dtypes) == 14
    for dt in dtypes:
        assert D.canonicalise_dtype(dt) == D._canonical(dt), dt
    numpy_kinds = {dt for dt in frame.dtypes if isinstance(dt, np.dtype)}
    assert D._numpy_canonical.cache_info().currsize == len(numpy_kinds)  # one entry per numpy dtype, none for the extension dtypes
    hits = D._numpy_canonical.cache_info().hits
    assert D.canonicalise_dtype(np.dtype(np.float32)) == "f32"
    assert D._numpy_canonical.cache_info().hits == hits + 1  # served from the memo
    assert D.canonicalise_dtype("float32") == "f32" and D.canonicalise_dtype(float) == D._canonical(float)  # a non-dtype argument is not memoised
