"""Warnings that tell callers when a row score depends on the batch, and the removed best_gain argument."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_engineering.row_wise_extremality import row_wise_extremality_index
from mlframe.feature_engineering.row_wise_extremality_reference import fit_extremality_reference


def test_extremality_without_reference_warns_that_scores_depend_on_the_batch() -> None:
    """With the default reference=None the score ranks within the batch, and the caller is told so."""
    df = pd.DataFrame({"c": np.arange(20, dtype=float)})
    with pytest.warns(UserWarning, match="depends on the other rows"):
        row_wise_extremality_index(df)


def test_extremality_with_fitted_reference_is_silent() -> None:
    """A fit-time reference gives batch-independent scores and emits no batch warning."""
    df = pd.DataFrame({"c": np.arange(20, dtype=float)})
    ref = fit_extremality_reference(df, ["c"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        scores = row_wise_extremality_index(df, columns=["c"], reference=ref)
    values = np.asarray(scores, dtype=float).reshape(-1)
    assert values.shape[0] == len(df)
    assert np.isfinite(values).all()


def test_evaluate_candidates_has_no_ignored_best_gain_parameter() -> None:
    """``best_gain`` was accepted and silently ignored (the per-workload best starts from -LARGE_CONST), so it is gone from the signature."""
    import inspect

    from mlframe.feature_selection.filters._evaluation_driver import evaluate_candidates

    assert "best_gain" not in inspect.signature(evaluate_candidates).parameters
