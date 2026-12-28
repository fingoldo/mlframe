"""The null maxima taken on the card over every partner design equal the maxima of the per-design scores."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _designs(monkeypatch, n_designs=3):
    """Resident partner designs on one column with a few forms, built the way the credit test builds them (the device build forced: 1200 rows are below its floor)."""
    monkeypatch.setenv("MLFRAME_CREDIT_DESIGN_DEVICE", "1")
    from mlframe.feature_selection.filters._unary_credit_interaction import _PartnerDesign
    from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms

    rng = np.random.default_rng(0)
    n = 1200
    x = rng.uniform(0.5, 3.0, n)
    mains = [rng.uniform(0.5, 3.0, n) for _ in range(2)]
    y = x * mains[0] + 0.3 * rng.standard_normal(n)
    forms = candidate_forms(x)[:6]
    designs = []
    for j in range(n_designs):
        basis = np.column_stack([np.sin((k + 1 + j) * mains[0]) for k in range(4)])
        designs.append(_PartnerDesign(x, y, mains, basis, forms))
    assert len(designs) == n_designs > 0
    assert all(hasattr(d.blocks[0], "__cuda_array_interface__") for d in designs)
    return designs, forms


def test_device_maxima_equal_the_maxima_of_the_per_design_scores(monkeypatch):
    """Same draws: the maximum over designs and gated forms from the card is the host maximum of the per-design score matrices."""
    from mlframe.feature_selection.filters._unary_credit_null_gpu import null_max_over_designs
    from mlframe.feature_selection.filters._unary_credit_stats import gate_mask

    designs, forms = _designs(monkeypatch)
    gate = gate_mask(forms)
    signs = np.random.default_rng(1).choice([-1.0, 1.0], size=(1200, 40))
    got = null_max_over_designs(designs, signs, gate)
    want = np.array([d.null_scores(signs) for d in designs])[:, gate].max(axis=(0, 1))
    assert got is not None and got.shape == (40,)
    np.testing.assert_array_equal(got, want)


def test_host_built_designs_and_the_forced_host_switch_decline(monkeypatch):
    """A design built on the host, or ``MLFRAME_CREDIT_NULL_DEVICE=0``, sends the caller to the per-design route."""
    from mlframe.feature_selection.filters._unary_credit_null_gpu import null_max_over_designs

    designs, forms = _designs(monkeypatch, 2)
    gate = np.ones(len(forms), dtype=bool)
    signs = np.ones((1200, 5))
    monkeypatch.setenv("MLFRAME_CREDIT_NULL_DEVICE", "0")
    assert null_max_over_designs(designs, signs, gate) is None
    monkeypatch.delenv("MLFRAME_CREDIT_NULL_DEVICE")
    designs[0].blocks = [np.zeros((1200, 2))]
    assert null_max_over_designs(designs, signs, gate) is None
    assert null_max_over_designs([], signs, gate) is None
