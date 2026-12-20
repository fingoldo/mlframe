"""Binary L-BFGS fit of ``ScaledLogistic`` with the objective on the device (``_logistic_lbfgs_device``): the coefficients equal the host objective's fit, the wide
probe takes the device route when the cache picks it, and a declined device leaves the host fit in charge."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from tests._cuda_require import require_cuda_device

require_cuda_device()

from mlframe.feature_selection.filters import _linear_probes as LP
from mlframe.feature_selection.filters import _logistic_lbfgs_device as D
from mlframe.feature_selection.filters import _logistic_lbfgs_ktc as K


def _design(n: int, p: int, seed: int = 0) -> "tuple[np.ndarray, np.ndarray]":
    """The sweep's design: float32 columns and 0/1 codes of a nonlinear function of five of them."""
    return K._make_inputs({"n_samples": n, "n_cols": p}) if seed == 0 else _seeded(n, p, seed)


def _seeded(n: int, p: int, seed: int) -> "tuple[np.ndarray, np.ndarray]":
    """A design like the sweep's under another seed, with an offset and a wide column so the standardisation matters."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p), dtype=np.float32)
    X[:, 1] = X[:, 1] * 50.0 + 1e3
    s = X[:, 0] - 0.02 * X[:, 1] + X[:, 2] * X[:, 3]
    return X, ((s + rng.standard_normal(n)) > np.median(s)).astype(np.int64)


@pytest.mark.parametrize("n,p,seed", [(1333, 600, 0), (6000, 80, 1)])
def test_device_objective_equals_host_fit(n, p, seed):
    """The device objective's coefficients match the host objective's fit on the same design (the minimiser is shared; only the summation order of the products differs)."""
    X, y = _design(n, p, seed)
    ref = K._host_variant(X, y)
    got = K._device_variant(X, y)
    np.testing.assert_allclose(got, ref, rtol=1e-7, atol=1e-9)


def test_wide_probe_takes_the_device_route(monkeypatch):
    """``ScaledLogistic.fit`` on a design past the Newton bound runs the device objective when the cache picks it, and its predictions equal the host fit's."""
    X, y = _design(1333, 600)
    monkeypatch.setattr(K, "device_chosen", lambda n, p: True)  # the cache's verdict: the device
    calls = []
    real = D.minimise_binary_device

    def spy(*a, **k):
        """Record the call, then run the device fit."""
        calls.append(a[0].shape)
        return real(*a, **k)

    monkeypatch.setattr(D, "minimise_binary_device", spy)
    dev = LP.ScaledLogistic(max_iter=200).fit(X, y)
    assert calls == [X.shape]
    monkeypatch.setattr(K, "device_chosen", lambda n, p: False)
    host = LP.ScaledLogistic(max_iter=200).fit(X, y)
    assert len(calls) == 1
    np.testing.assert_allclose(dev.predict_proba(X), host.predict_proba(X), rtol=1e-7, atol=1e-10)


def test_declined_device_leaves_the_host_fit(monkeypatch):
    """A device that cannot hold the design returns None and the host objective answers, with the host's coefficients."""
    X, y = _design(1333, 600)
    monkeypatch.setattr(K, "device_chosen", lambda n, p: True)
    monkeypatch.setattr(D, "minimise_binary_device", lambda *a, **k: None)
    got = LP.ScaledLogistic(max_iter=200).fit(X, y)
    ref = K._host_variant(X, y)
    np.testing.assert_allclose(np.concatenate([got.coef_.ravel(), got.intercept_]), ref, rtol=0, atol=0)
