"""Group-distance KTC entries (KL of the group bin counts, Wasserstein-1 of the groups): four placements, sweep runs in each, the call sites equal the per-group host functions."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _group_distance_fe_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._group_distance_fe import _group_bin_counts, _kl_from_bin_counts, _wasserstein1

_ENTRIES = (("kl", K._kl_auto, K._KL_SWEEP_ROWS, 1e-9, 1e-12), ("w1", K._w1_auto, K._W1_SWEEP_ROWS, 1e-9, 1e-9))


def _kl_host_numpy(counts, hist):
    """Per-group ``_kl_from_bin_counts``: the oracle."""
    return np.asarray([_kl_from_bin_counts(c, hist) for c in counts], dtype=np.float64)  # Intentional float64: statistic output


def _w1_host_numpy(x, gid, n_groups, global_sorted):
    """Per-group ``_wasserstein1`` of the finite values: the oracle."""
    fin = np.isfinite(x)
    return np.asarray([_wasserstein1(x[fin & (gid == g)], global_sorted) for g in range(n_groups)], dtype=np.float64)  # Intentional float64: statistic output


@pytest.mark.parametrize("spec", [K._KL_SPEC, K._W1_SPEC])
def test_registered_with_four_placements(spec):
    """Check that registered with four placements."""
    assert spec is not None and tuple(spec.residencies) == F.SWEEP_PLACEMENTS


def test_kl_call_site_equals_per_group_host_function():
    """Check that kl call site equals per group host function."""
    counts, hist = K._kl_sweep_inputs({"n_samples": 300})
    counts[3] = 0
    np.testing.assert_allclose(K.kl_from_bin_counts_auto(counts, hist), _kl_host_numpy(counts, hist), rtol=1e-9, atol=1e-12)


def test_group_bin_counts_leaves_out_rows_outside_the_bins():
    """Check that group bin counts leaves out rows outside the bins."""
    rows = {"a": np.asarray([0, 1, 2]), "b": np.asarray([3, 4])}
    got = _group_bin_counts(np.asarray([0, 1, -1, 1, 1]), rows, 3)
    np.testing.assert_array_equal(got, [[1, 1, 0], [0, 2, 0]])


def test_w1_call_site_equals_per_group_host_function():
    """Check that w1 call site equals per group host function."""
    x, gid, n_groups, gs, order = K._w1_sweep_inputs({"n_samples": 5_000})
    x[::50] = np.nan
    order = np.flatnonzero(np.isfinite(x))[np.argsort(x[np.isfinite(x)], kind="stable")]
    got = K.wasserstein1_groups_auto(x, gid, n_groups, gs, order)
    np.testing.assert_allclose(got, _w1_host_numpy(x, gid, n_groups, gs), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("entry", _ENTRIES, ids=[e[0] for e in _ENTRIES])
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(entry, scenario):
    """Check that sweep runs in every placement."""
    _, a, rows, rtol, atol = entry
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=rtol, atol=atol, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(rows) + 1
