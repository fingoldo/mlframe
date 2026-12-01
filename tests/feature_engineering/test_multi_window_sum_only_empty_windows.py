"""A sum-only multi_window_aggregate request skips empty windows in the repair loop and still repairs real cancellation."""

import numpy as np
import importlib

import pandas as pd
import pytest

mwa = importlib.import_module("mlframe.feature_engineering.multi_window_aggregate")


def _history() -> pd.DataFrame:
    """One entity: a 1e18 row followed by small values."""
    return pd.DataFrame({"entity": ["a"] * 6, "t": [0.0, 850.0, 900.0, 993.0, 996.0, 999.0], "amount": [1e18, 1.3, 2.7, 0.9, 4.1, 3.3]})


def _spy_direct(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record how many rows each _direct_window_agg repair call receives."""
    sizes: list = []
    real = mwa._direct_window_agg

    def _spy(*args, rows=None, **kwargs):
        """Record the repaired row count and forward."""
        sizes.append(int(np.asarray(rows).sum()) if rows is not None else -1)
        return real(*args, rows=rows, **kwargs)

    monkeypatch.setattr(mwa, "_direct_window_agg", _spy)
    return sizes


def test_empty_window_sum_only_is_not_repaired(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cutoff far past the history with a short horizon: the window is empty, the sum is 0 and no row enters the repair loop."""
    sizes = _spy_direct(monkeypatch)
    out = mwa.multi_window_aggregate(
        _history(),
        entity_col="entity",
        time_col="t",
        as_of=pd.DataFrame({"entity": ["a"], "as_of": [5000.0]}),
        agg_funcs={"amount": ["sum"]},
        lookback_horizons=[10],
    )
    assert out["amount_sum_last_10"].iloc[0] == 0.0
    assert sizes == []


def test_sum_only_cancellation_is_still_repaired(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-empty window swallowed by the 1e18 row is still recomputed directly (8.3 = 0.9 + 4.1 + 3.3)."""
    sizes = _spy_direct(monkeypatch)
    out = mwa.multi_window_aggregate(
        _history(),
        entity_col="entity",
        time_col="t",
        as_of=pd.DataFrame({"entity": ["a"], "as_of": [1000.0]}),
        agg_funcs={"amount": ["sum"]},
        lookback_horizons=[10],
    )
    assert out["amount_sum_last_10"].iloc[0] == pytest.approx(8.3)
    assert sizes == [1]
