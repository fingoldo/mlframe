"""fill_nans=False is honoured by the PySR sampling helper and by the legacy run_pysr_fe single-target delegation."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from mlframe.feature_engineering import bruteforce as bf


def _frame() -> pd.DataFrame:
    """A numeric frame with one NaN."""
    return pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0]})


@pytest.mark.parametrize("to_frame", [lambda d: d, lambda d: pl.from_pandas(d, nan_to_null=False)], ids=["pandas", "polars"])
def test_sample_keeps_nan_only_when_fill_nans_false(to_frame) -> None:
    """Median-imputed by default; left untouched with fill_nans=False."""
    df = to_frame(_frame())
    filled = bf._sample_pysr_frame(df, 10, 0, 10**9)
    kept = bf._sample_pysr_frame(df, 10, 0, 10**9, fill_nans=False)
    assert not filled["x"].isna().any()
    assert int(kept["x"].isna().sum()) == 1


def test_run_pysr_fe_forwards_fill_nans(monkeypatch: pytest.MonkeyPatch) -> None:
    """The single-target delegation passes fill_nans through instead of always imputing."""
    from mlframe.feature_engineering.basic import run_pysr_fe

    seen: dict = {}

    def _fake(df, **kwargs):
        """Record the keyword arguments."""
        seen.update(kwargs)
        return "model"

    monkeypatch.setattr(bf, "run_pysr_feature_engineering", _fake)
    df = pl.DataFrame({"x": [1.0, 2.0], "target_a": [0.0, 1.0]})
    with pytest.warns(DeprecationWarning):
        assert run_pysr_fe(df, fill_nans=False) == "model"
    assert seen["fill_nans"] is False
