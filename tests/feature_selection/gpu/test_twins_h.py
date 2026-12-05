"""Parity of the set-H GPU twins with their host functions on small random inputs (skipped without cupy)."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters.bases import _fourier_eval_njit
from mlframe.feature_selection.filters.bases_twin_gpu import fourier_eval_dev
from mlframe.feature_selection.filters._orthogonal_cluster_basis_fe import compute_cluster_aggregate
from mlframe.feature_selection.filters._orthogonal_cluster_basis_fe_twin_gpu import cluster_linear_aggregate_dev
from mlframe.feature_selection.filters._temporal_agg_fe import _expanding_stat_past_only
from mlframe.feature_selection.filters._temporal_agg_fe_twin_gpu import expanding_stat_past_only_dev
from mlframe.feature_selection.filters._stability_cluster_twin_gpu import marginal_abs_corr_dev


@pytest.mark.parametrize("real", ["double", "float"])
def test_fourier_twin_matches_host(real):
    """The device Fourier basis evaluation matches the host ``_fourier_eval_njit`` on 500 random points, within the tolerance of the float type."""
    rng = np.random.default_rng(0)
    z = rng.random(500)
    c = rng.standard_normal(6)
    host = _fourier_eval_njit(z, c)
    dev = cp.asnumpy(fourier_eval_dev(z, c, real=real))
    np.testing.assert_allclose(dev, host, rtol=1e-4 if real == "float" else 1e-9, atol=1e-5 if real == "float" else 1e-10)


@pytest.mark.parametrize("real", ["double", "float"])
def test_cluster_linear_aggregate_twin_matches_host_replay(real):
    """The device linear cluster aggregate, replayed from the host stats on data with NaNs, matches the host ``compute_cluster_aggregate``.

    Skips when the host combiner is non-linear for the input, because then there are no linear weights to replay.
    """
    import pandas as pd

    rng = np.random.default_rng(1)
    base = rng.standard_normal(300)
    X = pd.DataFrame({f"m{j}": base + 0.3 * rng.standard_normal(300) for j in range(4)})
    members = list(X.columns)
    _, stats = compute_cluster_aggregate(X, members, aggregator="mean_z", return_stats=True)
    if stats["weights"] is None:
        pytest.skip("host combiner is non-linear for this input")
    X_test = X.copy()
    X_test.iloc[::17, 1] = np.nan
    host = compute_cluster_aggregate(X_test, members, aggregator="mean_z", stats=stats)
    cols = [X_test[m].to_numpy() for m in members]
    dev = cp.asnumpy(cluster_linear_aggregate_dev(cols, stats["member_mean"], stats["member_std"], stats["signs"], stats["weights"], real=real))
    np.testing.assert_allclose(dev, host, rtol=1e-4 if real == "float" else 1e-9, atol=1e-5 if real == "float" else 1e-10)


@pytest.mark.parametrize("stat", ["count", "mean", "std", "min", "max"])
@pytest.mark.parametrize("real", ["double", "float"])
def test_expanding_stat_twin_matches_host(stat, real):
    """The device past-only expanding statistic per group matches the host ``_expanding_stat_past_only``, with NaN entries treated as equal."""
    rng = np.random.default_rng(2)
    n = 400
    codes = np.sort(rng.integers(0, 7, size=n)).astype(np.int64)
    vals = rng.standard_normal(n)
    vals[rng.random(n) < 0.1] = np.nan
    host = _expanding_stat_past_only(vals, codes, stat)
    dev = cp.asnumpy(expanding_stat_past_only_dev(vals, codes, stat, real=real))
    np.testing.assert_allclose(dev, host, rtol=1e-4 if real == "float" else 1e-9, atol=1e-5 if real == "float" else 1e-10, equal_nan=True)


@pytest.mark.parametrize("real", ["double", "float"])
def test_marginal_abs_corr_twin_matches_host_screen(real):
    """The device marginal absolute correlation screen matches the host formula, with a constant column scoring 0 on both sides."""
    rng = np.random.default_rng(3)
    n, k = 500, 9
    Xs = rng.standard_normal((n, k))
    Xs[:, 4] = 3.0  # constant column: must score 0 on both sides
    y = Xs[:, 0] * 0.7 + rng.standard_normal(n)
    # host screen, as in _stability_cluster._capped_numeric_idx (lines computing _marg_corr)
    yv = y - y.mean()
    ysd = float(yv.std())
    xc = Xs - Xs.mean(axis=0)
    sd = Xs.std(axis=0)
    good = sd > 32.0 * np.finfo(Xs.dtype).eps * np.abs(Xs).max(axis=0)
    host = np.where(good, np.abs((xc * yv[:, None]).mean(axis=0)) / (np.where(good, sd, 1.0) * ysd), 0.0)
    dev = cp.asnumpy(marginal_abs_corr_dev(Xs, y, real=real))
    np.testing.assert_allclose(dev, host, rtol=1e-4 if real == "float" else 1e-9, atol=1e-5 if real == "float" else 1e-10)
