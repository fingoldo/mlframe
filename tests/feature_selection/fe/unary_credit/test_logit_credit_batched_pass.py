"""The stacked null of the logit credit against its sequential reference: one column per batch with the same seeds gives the same verdicts, and the stacked Newton fit matches a converged optimiser."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from mlframe.feature_selection.filters import _unary_credit_logit as ucl
from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms

N = 1500


def _table(seed: int = 0) -> "tuple[np.ndarray, np.ndarray]":
    """Four columns: a log-driven signal, a sine-driven signal, a linear control and a noise column; a binary target."""
    rng = np.random.default_rng(seed)
    x1 = rng.lognormal(0.0, 1.0, N)
    x2 = rng.uniform(-4.0, 4.0, N)
    x3 = rng.normal(size=N)
    x4 = rng.normal(size=N)
    eta = 2.0 * np.log(x1) + 1.5 * np.sin(x2) + 0.5 * x3 - 1.0
    y = (rng.random(N) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
    return np.column_stack([x1, x2, x3, x4]), y


def test_one_column_per_batch_gives_the_stacked_verdicts(monkeypatch):
    """The sequential reference runs each column as its own batch (the batch budget of one element) with the same pre-drawn seeds: every verdict agrees with the stacked run."""
    X, y = _table()
    stacked = ucl.credit_columns_binary(X, y, seed=5)
    monkeypatch.setattr(ucl, "BATCH_ELEMENTS", 1)
    sequential = ucl.credit_columns_binary(X, y, seed=5)
    assert [v.form for v in stacked] == [v.form for v in sequential]
    for a, b in zip(stacked, sequential):
        assert a.replicated == b.replicated
        assert a.p_value == pytest.approx(b.p_value, abs=1e-12)
        assert a.effect == pytest.approx(b.effect, rel=1e-9, abs=1e-12)
    assert stacked[0].form is not None and stacked[0].form.name == "log"
    assert stacked[1].form is not None and stacked[1].form.name == "sin"
    assert stacked[3].form is None


def test_the_null_gains_of_a_stacked_group_equal_the_single_probe_gains(monkeypatch):
    """Two probes with different offsets and classes, run as one group and as two groups: the null gains agree to float rounding."""
    X, y = _table(seed=2)
    disc = np.arange(N // 2)
    probes = [
        ucl._probe_logit_credit(X[disc, 0], [X[disc, 2]], y[disc], list(candidate_forms(X[disc, 0])), 0.05, 11),
        ucl._probe_logit_credit(X[disc, 1], [X[disc, 2], X[disc, 3]], y[disc], list(candidate_forms(X[disc, 1])), 0.05, 12),
    ]

    def gains(budget: int) -> "list[np.ndarray]":
        """The first batch of null gains of both probes under one batch budget."""
        monkeypatch.setattr(ucl, "BATCH_ELEMENTS", budget)
        rngs = [np.random.default_rng(p.seed) for p in probes]
        out = ucl._null_gains(probes, [0, 1], rngs, 20, None)
        return [out[0], out[1]]

    grouped = gains(10**9)
    single = gains(1)
    for g, s in zip(grouped, single):
        np.testing.assert_allclose(g, s, rtol=1e-9, atol=1e-9)


def test_the_stacked_newton_fit_matches_a_converged_optimiser():
    """Each candidate of a stacked batch, with its own offset and class vector, reaches the log-likelihood of a converged logit fit (scipy BFGS) to within the Newton tolerance."""
    rng = np.random.default_rng(4)
    n = 400
    z = rng.normal(size=(n, 3))
    offsets = rng.normal(scale=0.5, size=(n, 3))
    y = (rng.random((n, 3)) < 1.0 / (1.0 + np.exp(-(offsets + 0.8 * z)))).astype(np.float64)
    zc = (z - z.mean(axis=0)) / z.std(axis=0)
    ll = np.asarray(ucl._newton_loglik(offsets, zc, y[:, :, None], 30, np.float64, np))[:, 0]
    for k in range(3):

        def negll(beta: np.ndarray, k: int = k) -> float:
            """Negative log-likelihood of the logit ``offset + a + b z`` for candidate ``k``."""
            eta = offsets[:, k] + beta[0] + beta[1] * zc[:, k]
            return float(np.sum(np.logaddexp(0.0, eta) - y[:, k] * eta)) + 1e-9 * float(beta @ beta)

        best = minimize(negll, np.zeros(2), method="BFGS", options={"gtol": 1e-10})
        converged = -best.fun
        assert ll[k] == pytest.approx(converged, rel=1e-7, abs=1e-6)
