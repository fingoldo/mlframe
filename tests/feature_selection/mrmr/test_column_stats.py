"""``MRMR.column_stats_`` / ``fit_meta_``: what the fit already held per column is returned after ``fit`` (training data of the MBHO meta-learner); nothing is recomputed."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters.mrmr import MRMR

EXPECTED_COLUMNS = ["column", "position", "is_engineered", "nbins", "mi_with_target", "mi_confident", "mi_confidence", "entropy", "su", "added_by_emit_both", "fe_step", "origin", "in_output", "support_rank", "mrmr_gain", "dropped_by"]


@pytest.fixture(scope="module")
def fitted():
    """One small fit with the signal in x2 (marginal) and x0*x1 (interaction)."""
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame(rng.standard_normal((n, 8)), columns=[f"x{i}" for i in range(8)])
    y = ((X.x0 * X.x1 + 0.7 * X.x2 + 0.3 * rng.standard_normal(n)) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MRMR(verbose=0, random_seed=0, fe_max_steps=1).fit(X, y), X


def test_one_row_per_column_with_the_documented_fields(fitted):
    """The table has the documented columns, one row per column of the final code matrix, raw columns first and flagged as not engineered."""
    m, X = fitted
    cs = m.column_stats_
    assert list(cs.columns) == EXPECTED_COLUMNS
    assert cs["position"].tolist() == list(range(len(cs)))
    assert cs["column"].tolist()[: X.shape[1]] == list(X.columns)
    assert not cs["is_engineered"].iloc[: X.shape[1]].any() and cs["is_engineered"].iloc[X.shape[1] :].all()
    assert (cs["nbins"] >= 1).all()


def test_values_are_the_ones_the_screen_held(fitted):
    """The signal column carries the largest raw marginal MI; a confirmed gain, when present, has a confidence in [0, 1]; the selection fate is joined by name."""
    m, X = fitted
    cs = m.column_stats_
    raw = cs.iloc[: X.shape[1]].set_index("column")
    assert raw["mi_with_target"].idxmax() == "x2"
    done = cs.dropna(subset=["mi_confident"])
    assert len(done) > 0 and done["mi_confidence"].between(0.0, 1.0).all()
    assert cs["in_output"].dtype == bool
    # the fate is joined by name: a column is in_output exactly when the finished output names it. Raw x2 itself is not asserted: under the default
    # redundancy_policy='drop' the output carries it inside add(x2, x0*x1) and x2__round_0p01, and the covered raw operand is dropped
    out_names = {str(c) for c in m.get_feature_names_out()}
    assert cs["in_output"].tolist() == [str(c) in out_names for c in cs["column"]]
    assert cs["in_output"].any()
    assert any("x2" in n for n in out_names), f"x2 carries the marginal signal and must reach the output; got {sorted(out_names)}"


def test_fit_meta_describes_the_target_and_the_gate(fitted):
    """The fit-level context: rows, classes, the entropy of the target (ln 2 for a balanced binary one), the strategy (the quantile scheme's default rule, sturges) and the relevance gate."""
    m, X = fitted
    meta = m.fit_meta_
    assert meta["n_rows"] == len(X) and meta["n_classes_y"] == 2 and meta["n_columns"] == len(m.column_stats_)
    assert meta["target_entropy"] == pytest.approx(np.log(2.0), abs=1e-2)
    assert (meta["binning_scheme"], meta["nbins_rule"], meta["nbins_cap"]) == ("quantile", "sturges", 48) and meta["effective_min_relevance_gain"] > 0.0
    assert sum(meta["class_frequencies"]) == pytest.approx(1.0)


def test_survives_pickle(fitted):
    """The table and the context are plain data and come back unchanged from a pickle round trip."""
    m, _ = fitted
    back = pickle.loads(pickle.dumps(m))  # nosec B301 - the bytes come from pickle.dumps of this test's own object
    pd.testing.assert_frame_equal(back.column_stats_, m.column_stats_)
    # NaN means "never set" in fit_meta_ (fe_interaction_ii_floor on a fit with under 30 routed pairs); a NaN comes back from pickle as a new float object, so
    # ``dict ==`` is False on it although nothing changed. Equal means: same keys, and each value equal or NaN on both sides.
    assert back.fit_meta_.keys() == m.fit_meta_.keys()
    for key, value in m.fit_meta_.items():
        other = back.fit_meta_[key]
        both_nan = isinstance(value, float) and isinstance(other, float) and value != value and other != other
        assert both_nan or other == value, key


def test_fit_meta_says_which_kind_of_number_mi_confidence_is(fitted):
    """The default (serial) confirmation reports the raw permutation failure rate of a tiny budget, not a p-value: ``fit_meta_`` says so."""
    m, _ = fitted
    assert m.fit_meta_["mi_confidence_kind"] == "one_minus_permutation_failure_rate"
    assert m.fit_meta_["mi_confidence_is_pvalue"] is False


@pytest.mark.parametrize(
    "n_workers,budget,is_pvalue",
    [(1, 99, False), (4, 2, False), (4, 3, True), (2, 99, True), (0, 99, False)],
)
def test_confidence_kind_follows_the_multi_worker_semantics(n_workers, budget, is_pvalue):
    """Multi-worker AND a budget above ``NMAX_NONPARALLEL_ITERS`` is the segmented route (one minus the add-one p-value); every other setting is the serial raw rate."""
    from types import SimpleNamespace

    from mlframe.feature_selection.filters._column_stats import _confidence_meta

    meta = _confidence_meta(SimpleNamespace(n_workers=n_workers, full_npermutations=budget))
    assert meta["mi_confidence_is_pvalue"] is is_pvalue
    assert meta["mi_confidence_kind"] == ("one_minus_add_one_pvalue" if is_pvalue else "one_minus_permutation_failure_rate")
