"""Small training-utils correctness: CSV reload keeps target names as strings, int-labelled column drops log, Series coercion returns ndarrays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.training.targets_performance import load_targets_performance
from mlframe.training.utils import coerce_to_numpy, drop_columns_from_dataframe


def test_load_keeps_numeric_and_na_like_target_names(tmp_path):
    """Targets named 1, NA and null survive a CSV round trip as the same strings."""
    path = tmp_path / "perf.csv"
    pd.DataFrame({"target_name": ["1", "NA", "null"], "target_type": ["a", "b", "c"], "m": [0.1, np.nan, 2.0]}).to_csv(path, index=False)
    frame = load_targets_performance(str(path))
    assert list(frame["target_name"]) == ["1", "NA", "null"]
    assert frame["m"].isna().sum() == 1


def test_drop_columns_with_int_labels_verbose():
    """Verbose drop of int column labels no longer raises TypeError in the log line."""
    df = pd.DataFrame(np.zeros((3, 3)))
    out = drop_columns_from_dataframe(df, [0, 1], verbose=1)
    assert list(out.columns) == [2]


def test_coerce_extension_series_returns_ndarray():
    """Nullable-Int and categorical Series come back as ndarrays, not ExtensionArrays."""
    for s in (pd.Series([1, None], dtype="Int64"), pd.Series(["a", "b"], dtype="category")):
        assert isinstance(coerce_to_numpy(s), np.ndarray)
