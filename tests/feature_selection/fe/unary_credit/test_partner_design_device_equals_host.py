"""The device build of a partner's null design equals the host build: the same projection, the same ranks, the same share of every residual."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _unary_credit_design_gpu as design
from mlframe.feature_selection.filters._unary_credit_interaction import partner_basis
from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms

cupy = pytest.importorskip("cupy")


def _inputs(n: int, seed: int = 0):
    """A column, four other columns, the basis of a partner, a target with a product effect and the 28 candidate forms."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 3.0, n)
    mains = [rng.uniform(0.5, 3.0, n) for _ in range(4)]
    z = rng.uniform(0.5, 3.0, n)
    y = np.log(x) * z + 0.3 * rng.standard_normal(n)
    return x, y, mains, partner_basis(z, z), candidate_forms(x)


@pytest.mark.parametrize("relaxed,tol", [("0", 1e-8), ("1", 2e-3)])
@pytest.mark.parametrize("n,count", [(1500, 28), (3000, 6), (2500, 1)])
def test_blocks_residual_and_scores_agree(monkeypatch, n, count, relaxed, tol):
    """Same q0 rank, same residual, same block ranks and the same share of the residual and of a random vector in every form's span, the device build in the critical dtype (float64 with the relaxation off, float32 on)."""
    monkeypatch.setenv("MLFRAME_CRIT_DTYPE_RELAXED", relaxed)
    x, y, mains, basis, forms = _inputs(n)
    forms = forms[:count]
    q0_h, res_h, blocks_h = design.design_arrays_host(x, y, mains, basis, forms)
    q0_d, res_d, blocks_d = design.design_arrays_device(x, y, mains, basis, forms)
    blocks_d = design.host_blocks(blocks_d)  # a device-built design keeps its blocks on the card
    assert int((np.linalg.norm(q0_d, axis=0) > 1e-8).sum()) == q0_h.shape[1]  # the device basis is fixed-width: its non-zero columns are the kept directions
    assert q0_d.shape[0] == q0_h.shape[0]
    np.testing.assert_allclose(res_d, res_h, rtol=0, atol=max(1e-9, tol * 1e-1))
    # the device keeps a fixed width and zeroes the directions under the tolerance: its non-zero columns are the host's kept directions
    assert [int((np.linalg.norm(q, axis=0) > 1e-8).sum()) for q in blocks_d] == [q.shape[1] for q in blocks_h]
    probe = np.random.default_rng(5).standard_normal(n)
    probe = probe - q0_h @ (q0_h.T @ probe)
    for qh, qd in zip(blocks_h, blocks_d):
        assert float(((qd.T @ probe) ** 2).sum()) == pytest.approx(float(((qh.T @ probe) ** 2).sum()), rel=tol, abs=tol * 1e-1 * n)
    shares_d, shares_h = design._scores_of((q0_d, res_d, blocks_d)), design._scores_of((q0_h, res_h, blocks_h))
    assert np.abs(shares_d - shares_h).max() <= tol * max(shares_h.max(), 1e-12)
    assert int(np.argmax(shares_d)) == int(np.argmax(shares_h))


def test_dispatch_falls_back_to_the_host_on_a_device_failure(monkeypatch):
    """A failing device build leaves the host to answer, with the same arrays."""
    x, y, mains, basis, forms = _inputs(1200)
    monkeypatch.setenv("MLFRAME_CREDIT_DESIGN_DEVICE", "1")
    monkeypatch.setattr(design, "design_arrays_device", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    _q0, res, blocks = design.design_arrays_dispatch(x, y, mains, basis, forms[:4])
    blocks = design.host_blocks(blocks)
    _q0_h, res_h, blocks_h = design.design_arrays_host(x, y, mains, basis, forms[:4])
    np.testing.assert_array_equal(res, res_h)
    assert len(blocks) == len(blocks_h)


def test_switch_zero_keeps_the_host(monkeypatch):
    """``MLFRAME_CREDIT_DESIGN_DEVICE=0`` never touches the device."""
    x, y, mains, basis, forms = _inputs(1200)
    monkeypatch.setenv("MLFRAME_CREDIT_DESIGN_DEVICE", "0")
    monkeypatch.setattr(design, "design_arrays_device", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the device was used")))
    _q0, res, blocks = design.design_arrays_dispatch(x, y, mains, basis, forms[:4])
    blocks = design.host_blocks(blocks)
    _q0_h, res_h, blocks_h = design.design_arrays_host(x, y, mains, basis, forms[:4])
    np.testing.assert_array_equal(res, res_h)
    assert len(blocks) == len(blocks_h) and len(blocks) > 0
