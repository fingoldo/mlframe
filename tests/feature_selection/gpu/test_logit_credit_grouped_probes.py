"""The unary logit credit fits every device-routed probe in one grouped launch, observed and null alike, with each probe's single-call log-likelihoods."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


def _probes(n: int, count: int):
    """``count`` probes of varied form counts and gates on ``n`` rows, and their binary classes."""
    from mlframe.feature_selection.filters._unary_credit_logit import _Probe
    from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms

    rng = np.random.default_rng(31)
    forms = candidate_forms(np.abs(rng.standard_normal(500)) + 0.5)  # the forms only label the rows here
    y = (rng.random(n) < 0.4).astype(np.float64)
    out = []
    for j in range(count):
        k = min(2 + j % 4, len(forms))
        z = rng.standard_normal((n, 1 + k))
        gate = np.zeros(k, dtype=bool)
        gate[: 1 + j % k] = True
        p_id = 1.0 / (1.0 + np.exp(-(0.3 * z[:, 0] - 0.4)))
        out.append(_Probe(offset=0.2 * rng.standard_normal(n), z=z, forms=forms[:k], gate=gate, p_id=p_id, level=0.05, seed=100 + j))
    return out, y


@pytest.fixture
def device_route(monkeypatch):
    """Send every probe to the device, as the kernel-tuning entry does at scale."""
    from mlframe.feature_selection.filters import _unary_credit_logit as L

    monkeypatch.setattr(L, "backend_choice", lambda *a, **k: "cuda")
    return L


def test_grouped_observed_equals_the_single_probe_calls(device_route, monkeypatch):
    """The observed deviances of the grouped launch are bit-equal to one call per probe, and the grouped kernel ran once."""
    import cupy as cp

    from mlframe.feature_selection.filters import _unary_credit_logit_cuda as C

    L = device_route
    probes, y = _probes(3000, 7)
    calls = []
    real = C.loglik_device_grouped

    def spy(*a, **k):
        """Count the grouped launches."""
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(C, "loglik_device_grouped", spy)
    grouped = L._observed_lrt(probes, y, cp)
    assert len(calls) == 1
    monkeypatch.setattr(L, "_grouped_loglik", lambda *a, **k: None)  # the per-probe calls
    single = L._observed_lrt(probes, y, cp)
    for g, s in zip(grouped, single):
        np.testing.assert_array_equal(g, s)


def test_grouped_null_equals_the_single_probe_calls(device_route, monkeypatch):
    """The null gains of the grouped launch are bit-equal to one call per probe with the same per-probe draws."""
    import cupy as cp

    L = device_route
    probes, _y = _probes(2500, 6)
    active = list(range(len(probes)))
    grouped = L._null_gains(probes, active, [np.random.default_rng(p.seed) for p in probes], 12, cp)
    monkeypatch.setattr(L, "_grouped_loglik", lambda *a, **k: None)
    single = L._null_gains(probes, active, [np.random.default_rng(p.seed) for p in probes], 12, cp)
    assert grouped.keys() == single.keys()
    for i in active:
        np.testing.assert_array_equal(grouped[i], single[i])
