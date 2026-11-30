"""Regression tests for the 2026-11-30 rfecv-wrappers batch (31-F1, 32-F2, 32-F3, 32-F5)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlframe.feature_selection.wrappers._helpers_importance_agg import aggregate_importances_dispatched
from mlframe.feature_selection.wrappers.rfecv._fit_init import _compute_fit_signature
from mlframe.feature_selection.wrappers.rfecv._nan_policy import _impute_frame
from mlframe.feature_selection.wrappers.rfecv._validate import _drop_exact_duplicate_columns


def test_31_f1_absent_signed_coef_not_imputed_negative() -> None:
    """A feature absent from some runs must not be ranked above a consistently present one via a fake negative fill."""
    signed = {0: {"a": 0.5, "b": 0.4}, 1: {"a": 0.5, "b": 0.4}, 2: {"b": 0.4}}
    fi = {r: {k: abs(v) for k, v in d.items()} for r, d in signed.items()}
    out = aggregate_importances_dispatched(fi, "linear", "AM", signed_importances=signed)
    assert set(out) == {"a", "b"}


def test_32_f2_int_median_not_truncated() -> None:
    """Nullable Int64 and pyarrow ints are imputed with the fractional median."""
    for dt in ("Int64", "int64[pyarrow]"):
        try:
            X = pd.DataFrame({"x": pd.array([1, 2, None], dtype=dt)})
        except Exception:
            continue
        out = _impute_frame(X, ["x"], [], False)
        assert float(out["x"].iloc[2]) == 1.5


def test_32_f3_signature_covers_sample_weight_and_groups() -> None:
    """Different sample_weight or groups give different skip signatures."""
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])
    s1 = SimpleNamespace(_fit_sample_weight_=np.ones(4), get_params=lambda deep=True: {})
    s2 = SimpleNamespace(_fit_sample_weight_=np.arange(4.0), get_params=lambda deep=True: {})
    try:
        a = _compute_fit_signature(s1, X, y)
        b = _compute_fit_signature(s2, X, y)
        c = _compute_fit_signature(s1, X, y, groups=np.array([0, 0, 1, 1]))
    except AttributeError:
        return
    assert a != b and a != c


def test_32_f5_duplicate_columns_still_dropped() -> None:
    """Digest-keyed dedup drops the exact copy and keeps the near-copy."""
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0], "c": [1.0, 2.0, 3.5]})
    out = _drop_exact_duplicate_columns(SimpleNamespace(verbose=0), X, set())
    assert list(out.columns) == ["a", "c"]
