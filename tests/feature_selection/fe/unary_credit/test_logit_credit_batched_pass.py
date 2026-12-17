"""The logit credit of one pass: a column's verdict and null do not depend on the other columns tested with it, and the stacked Newton fit of the observed deviances matches a converged optimiser."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from mlframe.feature_selection.filters import _unary_credit_logit as ucl
from tests.conftest import _need_cuda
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


def test_a_column_tested_alone_gets_the_verdict_it_gets_beside_the_others():
    """``_credit_tests`` stacks the observed deviances of the probes of a pass into one fit and runs each probe's null on its own seed: a probe tested alone gets the same best form, statistic and
    p-value as in the full batch."""
    X, y = _table()
    disc = np.arange(N // 2)
    probes = [
        ucl._probe_logit_credit(X[disc, j], [X[disc, k] for k in range(X.shape[1]) if k != j], y[disc], list(candidate_forms(X[disc, j])), 0.05, 20 + j) for j in range(X.shape[1])
    ]
    together = ucl._credit_tests(probes, y[disc])
    alone = [ucl._credit_tests([p], y[disc])[0] for p in probes]
    assert len(together) == len(alone) == X.shape[1]
    for a, b in zip(together, alone):
        assert a[0] == b[0]
        assert a[1] == pytest.approx(b[1], rel=1e-9, abs=1e-12)
        assert a[2] == pytest.approx(b[2], abs=1e-12)
    verdicts = ucl.credit_columns_binary(X, y, seed=5)
    assert verdicts[0].form is not None and verdicts[0].form.name == "log"
    assert verdicts[1].form is not None and verdicts[1].form.name == "sin"
    assert verdicts[3].form is None


def test_the_null_gains_of_a_probe_do_not_depend_on_the_other_probes():
    """Two probes with different offsets and classes: the null gains of each, run beside the other or alone with the same seed, are the same numbers."""
    X, y = _table(seed=2)
    disc = np.arange(N // 2)
    probes = [
        ucl._probe_logit_credit(X[disc, 0], [X[disc, 2]], y[disc], list(candidate_forms(X[disc, 0])), 0.05, 11),
        ucl._probe_logit_credit(X[disc, 1], [X[disc, 2], X[disc, 3]], y[disc], list(candidate_forms(X[disc, 1])), 0.05, 12),
    ]
    both = ucl._null_gains(probes, [0, 1], [np.random.default_rng(p.seed) for p in probes], 20, None)
    for i, p in enumerate(probes):
        alone = ucl._null_gains([p], [0], [np.random.default_rng(p.seed)], 20, None)[0]
        assert both[i].shape == (int(p.gate.sum()), 20)
        np.testing.assert_array_equal(both[i], alone)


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


def _stacked_numpy_observed(probes: list, y: np.ndarray) -> "list[np.ndarray]":
    """The observed deviances as the numpy stacked fit computed them before the fused kernel took them over (the reference for the kernel routes)."""
    n = y.shape[0]
    offsets, designs, sizes = [], [], []
    for p in probes:
        k = p.z.shape[1]
        offsets.append(np.repeat(p.offset[:, None], k + 1, axis=1))
        designs.append(np.hstack([p.z, np.zeros((n, 1))]))
        sizes.append(k + 1)
    ll = np.asarray(ucl._newton_loglik(np.hstack(offsets), np.hstack(designs), y[:, None], ucl.NEWTON_STEPS, np.float64, np))[:, 0]
    out, start = [], 0
    for size in sizes:
        seg = ll[start : start + size]
        start += size
        out.append(2.0 * (seg[:-1] - seg[-1]))
    return out


@pytest.mark.parametrize("route", ["host", pytest.param("device", marks=pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device"))])
def test_the_observed_deviances_of_the_fused_kernel_equal_the_stacked_numpy_fit(route, monkeypatch):
    """``_observed_lrt`` runs the observed classes through the fused logit kernel (every device-routed probe in one grouped launch) or its njit twin (one probe at a time); every probe's deviances
    equal the numpy stacked fit it replaced, and the route asked for is the one that ran."""
    X, y = _table(3)
    probes = [ucl._probe_logit_credit(X[:, j], [X[:, k] for k in range(X.shape[1]) if k != j], y, candidate_forms(X[:, j]), 0.01, j) for j in range(X.shape[1])]
    assert probes and all(p.z.shape[1] > 1 for p in probes)
    cp = None
    ran: "list[str]" = []
    if route == "device":
        cp = ucl._device_module()
        assert cp is not None, "a usable CUDA device was found, so the device module must load"
        monkeypatch.setattr(ucl, "backend_choice", lambda *a, **k: "cuda")
        real_device = ucl.try_loglik_device_grouped
        monkeypatch.setattr(ucl, "try_loglik_device_grouped", lambda *a, **k: (ran.append("device"), real_device(*a, **k))[1])
    else:
        real_host = ucl.loglik_host
        monkeypatch.setattr(ucl, "loglik_host", lambda *a, **k: (ran.append("host"), real_host(*a, **k))[1])
    got = ucl._observed_lrt(probes, y, cp)
    want = _stacked_numpy_observed(probes, y)
    assert ran == ([route] * len(probes) if route == "host" else ["device"])  # the device-routed probes share one launch
    assert len(got) == len(want) == len(probes)
    diffs = [float(np.max(np.abs(g - w) / np.maximum(np.abs(w), 1.0))) for g, w in zip(got, want)]
    assert max(diffs) < 1e-8, diffs
