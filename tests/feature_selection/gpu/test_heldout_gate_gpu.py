"""The device held-out cubic gate agrees with the host ``_heldout_smooth_r2_fast`` column by column."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _check(n, ties):
    """Compare the device scores of smooth, oscillating, tied and noise columns with the host ones."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._heldout_gate_gpu import prefetch_heldout_r2
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe import _heldout_smooth_r2_fast, _heldout_smooth_r2_prep

    rng = np.random.default_rng(3)
    u = rng.standard_normal(n).astype(np.float32)
    y = (np.sin(3 * u) + 0.3 * u + 0.1 * rng.standard_normal(n)).astype(np.float32)
    cols = {"smooth": u, "osc": (u * 0.5).astype(np.float32), "noise": rng.standard_normal(n).astype(np.float32), "lognorm": np.exp(u).astype(np.float32)}
    if ties:
        cols["tied"] = np.round(u).astype(np.float32)
        cols["const"] = np.full(n, 3.3, dtype=np.float32)
    prep = _heldout_smooth_r2_prep(y)
    got = prefetch_heldout_r2(cols, prep, _heldout_smooth_r2_fast)
    assert set(got) == set(cols)
    for c, x in cols.items():
        assert got[c] == pytest.approx(_heldout_smooth_r2_fast(x, prep), abs=2e-4), c


def test_heldout_gate_matches_host_without_ties():
    """Continuous columns."""
    _check(20000, False)


def test_heldout_gate_matches_host_with_ties_and_constant():
    """Tied and constant columns (the constant one goes to the host)."""
    _check(20000, True)
