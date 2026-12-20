"""The raw-column pre-screen keeps columns with a marginal binned-MI signal (a U shape included), drops most noise, and keeps non-finite columns unjudged."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl._candidate_pool import marginal_mi_pvalues, raw_column_pool

@pytest.fixture(autouse=True)
def _fresh_memos(monkeypatch):
    """Each test starts with empty pool and per-column pre-screen memos."""
    from collections import OrderedDict

    from mlframe.feature_selection.filters._mrmr_fit_impl import _candidate_pool as pool_mod

    monkeypatch.setattr(pool_mod, "_POOL_MEMO", OrderedDict())
    monkeypatch.setattr(pool_mod, "_PRESCREEN_MEMO", OrderedDict())


_spec = importlib.util.spec_from_file_location("pool_planted", Path(__file__).resolve().parents[1] / "_synth" / "pool_planted.py")
_planted = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_planted)


def test_weak_u_shape_column_is_in_the_pool_and_most_noise_is_not():
    """``sig_x`` of the U-shape generator passes at the loose bound; with 99 noise columns about p_loose of them do, plus the top-k."""
    X, y, _planted_names = _planted.make_weak_marginal_shape(n=20000, p=100, seed=0, strength=1.0)
    pool = raw_column_pool(X, y, top_k=5)[0]
    assert "sig_x" in pool
    assert len(pool) < 45


def test_hidden_periodic_and_xor_like_columns_are_not_promised_by_the_prescreen():
    """A fast oscillation is invisible to the binned MI, which is why those families keep all columns: the pre-screen does not rank ``sig_x`` above the noise."""
    X, y, _ = _planted.make_hidden_periodic(n=20000, p=40, seed=0, freq=20.0)
    codes_pool = raw_column_pool(X, y, top_k=1, p_loose=0.0)[0]
    assert len(codes_pool) <= 2  # at most the one top-by-MI column (not necessarily sig_x)


def test_non_finite_columns_are_kept_unjudged():
    """A column with a NaN on the subsample cannot be coded here and stays in the pool."""
    rng = np.random.default_rng(0)
    n = 5000
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)})
    X.loc[3, "b"] = np.nan
    y = rng.integers(0, 2, n)
    assert "b" in raw_column_pool(X, y, p_loose=0.0, top_k=0)[0]


def test_mi_and_pvalue_of_an_informative_and_an_independent_column():
    """An informative column has a small p-value and a larger MI than an independent one."""
    rng = np.random.default_rng(1)
    m = 8000
    y = rng.integers(0, 2, m)
    informative = np.clip((y * 3 + rng.integers(0, 7, m)), 0, 9)
    independent = rng.integers(0, 10, m)
    mi, p = marginal_mi_pvalues(np.vstack([informative, independent]).astype(np.int16), np.array([10, 10]), y)
    assert mi[0] > mi[1] and p[0] < 1e-6 and p[1] > 0.001


def test_fit_with_the_relevant_pool_runs_and_keeps_the_strong_column():
    """``MRMR(fe_shape_pool="relevant")`` fits end to end with the hinge, wavelet and scorer-variant families on and still selects the planted column; the default arm selects it too."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y, _names = _planted.make_weak_marginal_shape(n=4000, p=16, seed=0, strength=2.0)
    chosen = {}
    for arm in ("all", "relevant"):
        MRMR._FIT_CACHE.clear()
        m = MRMR(verbose=0, random_seed=0, n_jobs=1, fe_max_steps=1, fe_shape_pool=arm, fe_hinge_enable=True, fe_wavelet_enable=True).fit(X, y)
        chosen[arm] = list(m.get_feature_names_out())
        assert any("sig_x" in c for c in chosen[arm]), (arm, chosen[arm])


class _Est:
    """The estimator attributes the pool reads."""

    fe_shape_pool = "all"
    fe_check_pairs_subsample_n = 0
    _fe_shared_subsample_idx = None


def test_blocked_prescreen_equals_the_one_block_prescreen(monkeypatch):
    """The pre-screen codes and scores its columns in blocks; each column's MI and p-value, and so the pool, do not depend on the block."""
    from mlframe.feature_selection.filters._mrmr_fit_impl import _candidate_pool as P

    X, y, _ = _planted.make_weak_marginal_shape(n=20000, p=100, seed=0, strength=1.0)
    from collections import OrderedDict

    monkeypatch.setattr(P, "_PRESCREEN_MEMO", OrderedDict())
    ref = raw_column_pool(X, y, top_k=5)[0]
    monkeypatch.setattr(P, "_PRESCREEN_MEMO", OrderedDict())  # every column coded again, not served from the per-column memo
    monkeypatch.setattr(P, "_PRESCREEN_BLOCK_BYTES", 1)  # the smallest block: 16 columns
    assert raw_column_pool(X, y, top_k=5)[0] == ref


def test_wide_frame_takes_the_pool_cut_to_the_highest_mi_columns(monkeypatch):
    """Under ``fe_shape_pool="all"`` the columns stay as given while their basis fits the memory; past it the family gets the pre-screen pool, cut to the columns of highest MI the
    budget holds (the planted U-shape column among them), in frame order."""
    from mlframe.feature_selection.filters._mrmr_fit_impl import _candidate_pool as P

    X, y, _ = _planted.make_weak_marginal_shape(n=20000, p=100, seed=0, strength=1.0)
    cols = list(X.columns)
    per_col = len(X) * P._BASIS_BYTES_PER_SOURCE_ROW
    monkeypatch.setattr("mlframe.feature_selection.filters._feature_engineering_mem_budget.host_share_bytes", lambda cap, share: 200 * per_col)
    assert P.restrict_to_shape_pool(_Est(), X, y, cols) == cols
    monkeypatch.setattr("mlframe.feature_selection.filters._feature_engineering_mem_budget.host_share_bytes", lambda cap, share: 6 * per_col)
    got = P.restrict_to_shape_pool(_Est(), X, y, cols)
    pool = raw_column_pool(X, y)[0]
    assert len(pool) > 6 and len(got) == 6 and set(got) <= set(pool) and "sig_x" in got
    assert got == [c for c in cols if c in set(got)]


def test_joint_counts_equal_the_flat_bincount_and_a_negative_code_raises():
    """The compiled joint table gives the MI and p-values of the flat-index ``bincount`` formulation exactly; a negative code still raises ``bincount``'s error."""
    from mlframe.feature_selection.filters._mrmr_fit_impl import _candidate_pool as P

    rng = np.random.default_rng(4)
    codes = rng.integers(0, 10, size=(37, 5000)).astype(np.int16)
    codes[3] = np.minimum(codes[3], 2)
    y = rng.integers(0, 3, size=5000) * 7 + 1
    levels = np.array([len(np.unique(r)) for r in codes])
    mi, _p = P.marginal_mi_pvalues(codes, levels, y)
    _, yd = np.unique(y, return_inverse=True)
    joint = np.bincount((np.arange(37)[:, None] * 10 + codes.astype(np.int64)).ravel() * 3 + np.tile(yd, 37), minlength=37 * 10 * 3).reshape(37, 10, 3).astype(np.float64)
    px, py = joint.sum(axis=2, keepdims=True), joint.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = joint * (np.log(joint) + np.log(5000.0) - np.log(px) - np.log(py))
    np.testing.assert_array_equal(mi, np.nansum(np.where(joint > 0, term, 0.0), axis=(1, 2)) / 5000)
    bad = codes.copy()
    bad[0, 0] = -1
    with pytest.raises(ValueError):
        P.marginal_mi_pvalues(bad, levels, y)
