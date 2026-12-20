"""The auto scorer scores the column-separable scorers (plug-in, KSG, copula, dCor, HSIC, xi) in one batched call per bootstrap resample; the output must equal the per-column path."""

import numpy as np
import pandas as pd
import pytest

import mlframe.feature_selection.filters._orth_auto_scorer_fe as auto


def _frame(n: int = 1200, p: int = 6, seed: int = 0, ties: bool = False) -> pd.DataFrame:
    """A numeric frame of ``p`` standard-normal columns, optionally rounded so the columns carry ties."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    return frame.round(1) if ties else frame


@pytest.mark.parametrize("target", ["binary", "multiclass"])
@pytest.mark.parametrize("ties", [False, True])
def test_batched_bootstrap_scores_equal_the_per_column_path(monkeypatch, target, ties):
    """Same winners, same LCBs and same uplift with the batch on and off."""
    X = _frame(ties=ties)
    rng = np.random.default_rng(1)
    signal = X["x0"].to_numpy() * X["x1"].to_numpy() + 0.5 * rng.normal(size=len(X))
    y = (signal > 0).astype(int) if target == "binary" else np.digitize(signal, [-0.5, 0.5]).astype(int)
    batched = auto.hybrid_orth_mi_auto_scorer_fe(X, y)
    monkeypatch.setattr(auto, "_batched_bootstrap_values", lambda *a, **k: None)
    per_column = auto.hybrid_orth_mi_auto_scorer_fe(X, y)
    got = batched[0] if isinstance(batched, tuple) else batched
    ref = per_column[0] if isinstance(per_column, tuple) else per_column
    assert got.equals(ref)


def test_a_continuous_target_batches_every_scorer_but_plug_in():
    """A float target with many values is batched for every scorer but the plug-in, which needs integer labels and is left to the per-column path."""
    cols = [np.random.default_rng(2).normal(size=300)]
    y = np.random.default_rng(3).normal(size=300)
    boot = [np.arange(300)]
    hyper = {"nbins": 10, "n_neighbors": 3, "copula_n_bins": 20, "dcor_n_sample": 100, "n_jobs": 1}
    got = auto._batched_bootstrap_values(cols, y, boot, 0, hyper)
    assert got is not None
    assert set(got) == {"ksg", "copula", "dcor", "hsic", "xi", "tail_dep"}


@pytest.mark.parametrize("ties", [False, True])
def test_batched_scores_equal_the_per_column_path_for_a_continuous_target(monkeypatch, ties):
    """With a continuous target the batch on and off give the same table."""
    X = _frame(ties=ties)
    rng = np.random.default_rng(1)
    y = (X["x0"].to_numpy() * X["x1"].to_numpy() + 0.5 * rng.normal(size=len(X))).astype(np.float64)
    batched = auto.hybrid_orth_mi_auto_scorer_fe(X, y)
    monkeypatch.setattr(auto, "_batched_bootstrap_values", lambda *a, **k: None)
    per_column = auto.hybrid_orth_mi_auto_scorer_fe(X, y)
    got = batched[0] if isinstance(batched, tuple) else batched
    ref = per_column[0] if isinstance(per_column, tuple) else per_column
    assert got.equals(ref)


def test_a_column_with_missing_values_does_not_send_the_finite_columns_to_the_per_column_path(monkeypatch):
    """With one NaN column among finite ones the finite columns are batched together, and the selection table equals the one the all-per-column path gives."""
    import numpy as np
    import pandas as pd

    from mlframe.feature_selection.filters import _orth_auto_scorer_fe as A

    rng = np.random.default_rng(0)
    n = 1500
    raw = pd.DataFrame({f"r{i}": rng.standard_normal(n) for i in range(4)})
    raw.loc[rng.random(n) < 0.1, "r2"] = np.nan
    eng = pd.DataFrame({"r0__p2": raw["r0"] ** 2, "r1__p2": raw["r1"] ** 2, "r2__p2": raw["r2"] ** 2})
    y = (raw["r0"].fillna(0) + 0.5 * rng.standard_normal(n) > 0).astype(np.int64).to_numpy()
    seen = []
    real = A._batched_bootstrap_values
    monkeypatch.setattr(A, "_batched_bootstrap_values", lambda c, *a, **k: (seen.append(len(c)), real(c, *a, **k))[1])
    got = A.select_best_scorer_per_column(raw, eng, y, n_boot=3, n_jobs=1)
    assert seen == [3, 2]  # three finite source columns, then the two finite engineered ones
    monkeypatch.setattr(A, "_batched_bootstrap_values", lambda *a, **k: None)
    want = A.select_best_scorer_per_column(raw, eng, y, n_boot=3, n_jobs=1)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True), check_exact=False, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("n_boot", [1, 2, 7, 8, 9, 17, 30, 129])
def test_row_lcbs_equal_the_scalar_lcb(n_boot):
    """``_lcb_rows`` of a matrix equals ``_compute_lcb`` of each row bit for bit, at every scale and with a NaN row."""
    rng = np.random.default_rng(n_boot)
    for scale in (1e-6, 1.0, 1e4):
        V = rng.normal(size=(200, n_boot)) * scale + rng.random((200, 1)) * 3 * scale
        V[5] = np.nan
        got = auto._lcb_rows(V)
        ref = np.array([auto._compute_lcb(r) for r in V])
        assert np.array_equal(got, ref)


def test_fully_batched_columns_take_the_table_path(monkeypatch):
    """When the batch covers every scorer, no column goes through the per-column LCB, and the tables equal the per-column ones."""
    X = _frame(n=600, p=5)
    y = (X["x0"].to_numpy() > 0).astype(int)
    cols = [X[c].to_numpy() for c in X.columns]
    cols[3] = cols[3].copy()
    cols[3][::50] = np.nan  # one column the batch leaves to the per-column path
    boot = auto._bootstrap_subsample_indices(len(X), 6, 0)
    hyper = {"nbins": 10, "n_neighbors": 3, "copula_n_bins": 20, "dcor_n_sample": 100, "n_jobs": 1}
    call = auto.bound_scorer_dispatch(nbins=10, n_neighbors=3, copula_n_bins=20, dcor_n_sample=100)
    ref = [auto._bootstrap_lcb_per_scorer(c, y, boot, 0, call) for c in cols]  # every column scored on its own
    seen: list = []
    real = auto._bootstrap_lcb_per_scorer
    monkeypatch.setattr(auto, "_bootstrap_lcb_per_scorer", lambda x, *a, **k: (seen.append(1), real(x, *a, **k))[1])
    got = auto._bootstrap_lcb_tables(cols, y, boot, 0, call, 1, hyper)
    assert len(seen) == 1, "only the column with a missing value takes the per-column path"
    assert got == ref
