"""Device Knuth bin count, Bayesian Blocks change points and edges match the host ``_knuth_best_M``, ``_bayesian_blocks_inner`` and ``_bayesian_blocks_bin_edges`` for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._discretization_edges_twin_gpu import (
    bayesian_blocks_bin_edges_dev,
    bayesian_blocks_inner_dev,
    knuth_best_M_dev,
)
from mlframe.feature_selection.filters.discretization._discretization_edges import (
    _bayesian_blocks_bin_edges,
    _bayesian_blocks_inner,
    _knuth_best_M,
)


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=800):
    """A continuous mixture and a tie-heavy integer column, sorted."""
    rng = np.random.default_rng(seed)
    cont = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(4, 0.5, n // 2)])
    return np.sort(cont), np.sort(rng.integers(0, 9, n).astype(np.float64))  # Intentional float64: host reference values


@pytest.mark.parametrize("seed", [0, 1])
def test_knuth_best_M_device_matches_host(seed):
    """Device Knuth bin count equals the host _knuth_best_M on continuous and tie-heavy data."""
    _needs_gpu()
    cont, ties = _data(seed)
    errs = []
    for a in (cont, ties):
        lo, hi = float(a[0]), float(a[-1])
        host = int(_knuth_best_M(a, lo, hi, 64))
        dev = knuth_best_M_dev(a, lo, hi, 64)
        assert dev is not None
        errs.append(abs(host - dev))
    max_err = max(errs)
    print(f"seed {seed} knuth best M max abs error {max_err}")
    assert max_err == 0


@pytest.mark.parametrize("seed", [0, 1])
def test_bayesian_blocks_inner_device_matches_host(seed):
    """Device Bayesian Blocks change points equal the host _bayesian_blocks_inner."""
    _needs_gpu()
    cont, _ = _data(seed, n=300)
    t = np.unique(cont)
    ncp = 4.0 - np.log(73.53 * 0.05 * (t.size**-0.478))
    host = _bayesian_blocks_inner(t, ncp)
    dev = bayesian_blocks_inner_dev(t, ncp)
    assert dev is not None
    max_err = float(np.max(np.abs(host.astype(np.int64) - dev))) if host.size == dev.size and host.size else float(abs(host.size - dev.size))
    print(f"seed {seed} change points {host.size} max abs error {max_err}")
    assert max_err == 0


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("placement", ["start", "midpoint"])
def test_bayesian_blocks_edges_device_matches_host(seed, placement):
    """Device Bayesian Blocks bin edges match the host _bayesian_blocks_bin_edges to 1e-12."""
    _needs_gpu()
    cont, _ = _data(seed, n=300)
    host = _bayesian_blocks_bin_edges(cont, edge_placement=placement)
    dev = bayesian_blocks_bin_edges_dev(cont, edge_placement=placement)
    assert dev is not None
    assert host.shape == dev.shape
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} {placement} edges {host.size} max abs error {max_err}")
    assert max_err < 1e-12


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("placement", ["start", "midpoint"])
def test_bayesian_blocks_edges_fully_on_device_exact(seed, placement):
    """Device Bayesian Blocks edges, computed fully on the device, equal the host edges exactly."""
    _needs_gpu()
    cont, _ = _data(seed, n=300)
    host = _bayesian_blocks_bin_edges(cont, edge_placement=placement)
    dev = bayesian_blocks_bin_edges_dev(cont, edge_placement=placement)
    assert dev is not None
    err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} {placement} device-edges max abs error {err}")
    assert host.shape == dev.shape and np.array_equal(host, dev)


@pytest.mark.parametrize("placement", ["start", "midpoint"])
def test_bayesian_blocks_edges_ties_and_nonfinite_exact(placement):
    """Device Bayesian Blocks edges equal the host exactly on tie-heavy data and on data with NaN and inf."""
    _needs_gpu()
    rng = np.random.default_rng(7)
    ties = rng.integers(0, 12, 400).astype(np.float64)  # Intentional float64: host reference values
    host = _bayesian_blocks_bin_edges(ties, edge_placement=placement)
    dev = bayesian_blocks_bin_edges_dev(ties, edge_placement=placement)
    assert dev is not None
    err_t = float(np.max(np.abs(host - dev)))
    print(f"ties {placement} device-edges max abs error {err_t}")
    assert np.array_equal(host, dev)
    cont, _ = _data(3, n=300)
    mixed = cont.copy()
    mixed[::17] = np.nan
    mixed[5::23] = np.inf
    host = _bayesian_blocks_bin_edges(mixed, edge_placement=placement)
    dev = bayesian_blocks_bin_edges_dev(mixed, edge_placement=placement)
    assert dev is not None
    err_n = float(np.max(np.abs(host - dev)))
    print(f"nonfinite {placement} device-edges max abs error {err_n}")
    assert np.array_equal(host, dev)


@pytest.mark.parametrize("kind", ["mixture", "tie_heavy", "uniform"])
def test_bayesian_blocks_float_fit_and_both_argmax_forms_pick_the_host_change_points(kind):
    """The block term in single precision, and the warp-shuffle argmax against the shared-memory tree, choose the host's change points on a column with real structure."""
    _needs_gpu()
    from mlframe.feature_selection.filters.discretization._discretization_edges import _bayesian_blocks_inner
    from mlframe.feature_selection.filters._discretization_edges_twin_gpu import bayesian_blocks_inner_dev

    rng = np.random.default_rng(11)
    if kind == "mixture":
        a = np.concatenate([rng.standard_normal(1200), 4 + 0.3 * rng.standard_normal(800)])
    elif kind == "tie_heavy":
        a = np.round(np.concatenate([rng.standard_normal(1500), 3 + 0.2 * rng.standard_normal(500)]), 2)
    else:
        a = rng.random(2000)
    t = np.unique(a)
    prior = 4 - np.log(73.53 * 0.05 * len(t) ** -0.478)
    host = np.asarray(_bayesian_blocks_inner(t, prior))
    for variant in ("warp", "tree"):
        for fit in ("float", "double"):
            dev = bayesian_blocks_inner_dev(t, prior, "double", fit, variant)
            assert dev is not None and len(dev) == len(host), (variant, fit)
            # a near-tie of two start points may resolve differently in single precision: the cut must stay within one point of the host's
            assert np.abs(dev - host).max() <= 1, (variant, fit, dev, host)
        assert np.array_equal(bayesian_blocks_inner_dev(t, prior, "double", "double", variant), host)
