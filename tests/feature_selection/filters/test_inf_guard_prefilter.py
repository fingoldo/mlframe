"""The fit-entry +/-inf guard scans only the columns the finite pre-filter does not clear: a column-major frame's finite columns are checked in one pass over its matrix, an inf is still
reported by its column name, NaN is still allowed, and a duplicated column name is scanned one by one."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _edge_pool
from mlframe.feature_selection.filters import _fit_entry_finite_device as F
from mlframe.feature_selection.filters._mrmr_validate_transform import _check_input_columns


def _frame(inf_col: "int | None" = None) -> pd.DataFrame:
    """A float32 frame over one column-major array, a NaN in column 4 and, when asked, an inf in ``inf_col``."""
    A = np.asfortranarray(np.random.default_rng(0).standard_normal((3000, 40)).astype(np.float32))
    A[::5, 4] = np.nan
    if inf_col is not None:
        A[17, inf_col] = -np.inf
    return pd.DataFrame(A, columns=[f"c{j}" for j in range(40)], copy=False)


@pytest.fixture
def host_route(monkeypatch):
    """The host route (no device scan), with the items handed to the per-column scan recorded."""
    monkeypatch.setattr(F, "inf_and_finite_columns_device", lambda *a, **k: None)
    seen: list = []
    real = _edge_pool.map_on_edge_pool
    monkeypatch.setattr(_edge_pool, "map_on_edge_pool", lambda fn, items, **k: (seen.extend(items), real(fn, items, **k))[1])
    return seen


def test_only_the_columns_with_a_non_finite_cell_are_scanned(host_route):
    """NaN is allowed; the NaN column is the only one the per-column scan sees."""
    _check_input_columns(_frame())
    assert host_route == [4]


def test_an_inf_column_is_still_reported_by_name(host_route):
    """The inf column is scanned and named in the error."""
    with pytest.raises(ValueError, match="'c23'"):
        _check_input_columns(_frame(inf_col=23))
    assert sorted(host_route) == [4, 23]


def test_a_duplicated_name_is_scanned_column_by_column(host_route):
    """Two columns share a name, the second holds an inf: neither is cleared by name, and the inf is found."""
    X = _frame()
    dup = pd.concat([X, pd.DataFrame({"c7": np.where(np.arange(3000) == 9, np.inf, 1.0).astype(np.float32)})], axis=1)
    with pytest.raises(ValueError, match="'c7'"):
        _check_input_columns(dup)
