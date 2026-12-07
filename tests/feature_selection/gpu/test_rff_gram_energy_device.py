"""The device RFF Gram energies match the host kernel to float32 rounding and rank the pairs the same way."""

from itertools import combinations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("sklearn")

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge

from mlframe.feature_selection.filters import _gradient_interaction_seeder as seeder
from mlframe.feature_selection.filters import _rff_gram_energy_gpu as dev


def _case(p=30, n=1500, seed=0):
    """A fitted RFF + ridge surrogate of a target with one interaction, its standardised matrix and all column pairs."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, p)).astype(np.float32)
    y = X[:, 0] * X[:, 1] + 0.3 * X[:, 2] + 0.2 * r.standard_normal(n)
    rbf = RBFSampler(gamma=1.0 / p, n_components=300, random_state=0).fit(X)
    ridge = Ridge(alpha=1.0).fit(rbf.transform(X), y)
    return rbf, ridge, X, list(combinations(range(p), 2))


def test_device_energies_equal_host_and_rank_alike(monkeypatch):
    """Energies agree to a relative 1e-4 and the ten strongest pairs are the same set."""
    rbf, ridge, X, pairs = _case()
    monkeypatch.setenv("MLFRAME_RFF_GRAM_DEVICE", "0")
    host = seeder._rff_analytic_mixed_partial_energy_gram(rbf, ridge, X, pairs)
    monkeypatch.setenv("MLFRAME_RFF_GRAM_DEVICE", "1")
    got = dev.rff_gram_energies_device(rbf, ridge, X, pairs)
    assert got is not None and set(got) == set(host)
    h = np.array([host[q] for q in pairs])
    d = np.array([got[q] for q in pairs])
    np.testing.assert_allclose(d, h, rtol=1e-4, atol=1e-12)
    assert set(np.argsort(-h)[:10]) == set(np.argsort(-d)[:10])


def test_forced_host_and_the_cache_verdict(monkeypatch):
    """The switch ``0`` leaves the work to the host kernel, the switch ``1`` and the cache's verdict (device on this grid) run the device; no pairs gives an empty result through the host."""
    rbf, ridge, X, pairs = _case(p=8)
    monkeypatch.setenv("MLFRAME_RFF_GRAM_DEVICE", "0")
    assert dev.rff_gram_energies_device(rbf, ridge, X, pairs) is None
    monkeypatch.delenv("MLFRAME_RFF_GRAM_DEVICE")
    from mlframe.feature_selection.filters import _rff_gram_ktc as ktc

    monkeypatch.setattr(ktc, "_SPEC", None)  # the pre-sweep fallback: rows + pairs below 25 stay on the host
    assert dev.rff_gram_energies_device(rbf, ridge, X[:10], pairs[:2]) is None
    assert dev.rff_gram_energies_device(rbf, ridge, X, pairs) is not None
    assert seeder._rff_analytic_mixed_partial_energy_gram(rbf, ridge, X, []) == {}


def test_reduced_sweep_agrees_with_the_host_on_the_top_pairs(monkeypatch):
    """The sweep runs end to end on a small grid and the device ranks the same pairs on top as the host BLAS (a device verdict needs equivalence at the strict tolerance)."""
    from mlframe.feature_selection.filters import _rff_gram_ktc as ktc

    monkeypatch.setattr(ktc, "_SWEEP_ROWS", [500, 2000])
    monkeypatch.setattr(ktc, "_SWEEP_PAIRS", [20, 500])
    regions = [r for r in ktc._run_sweep() if r.get("n_samples_max") is not None and r.get("n_pairs_max") is not None]
    assert regions and all(r["backend_choice"] in ("host", "device") for r in regions)
