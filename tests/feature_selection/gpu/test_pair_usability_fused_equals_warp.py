"""The fused all-forms pair-usability kernel gives the generic warp kernel's float32 values: ordinary, zero-divisor, constant, heavy-tie and negative columns, all pair forms and subsets of them."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import batch_pair_usability_corr_gpu as B

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not (cp.cuda.is_available() and B._CUDA_AVAIL), reason="no usable CUDA device")


def _operands(n=6000, k=24, seed=0):
    """Float32 operand rows with the awkward cases: zeros (ratio guard), a constant, heavy ties, negatives, a skewed column."""
    rng = np.random.default_rng(seed)
    ops = rng.standard_normal((k, n)).astype(np.float32)
    ops[0, ::7] = 0.0
    ops[1] = 3.0
    ops[2] = np.round(ops[2] * 3.0) / 3.0
    ops[3] = -np.abs(ops[3])
    ops[4] = np.exp(ops[4])
    ops[5, :50] = 1e-14
    y = (ops[7] * ops[8] + 0.3 * rng.standard_normal(n)).astype(np.float32)
    return y, ops


@pytest.mark.parametrize("forms", [B.ALL_PAIR_FORM_IDS, np.array([B.FORM_X0_MUL_X1, B.FORM_X0_DIV_X1]), np.array([B.FORM_X0, B.FORM_X1_SQ, B.FORM_X1SQ_DIV_X0])])
def test_fused_equals_generic_warp(forms, monkeypatch):
    """Per (pair, form) value of the fused kernel equals the generic warp kernel's."""
    y, ops = _operands()
    rng = np.random.default_rng(1)
    a = rng.integers(0, ops.shape[0], 400).astype(np.int64)
    b = rng.integers(0, ops.shape[0], 400).astype(np.int64)
    monkeypatch.setenv("MLFRAME_USABILITY_CORR_KERNEL", "warp")
    ref = B._batch_pair_usability_corr_cuda_warp_typed(y, ops, a, b, np.asarray(forms), np.float32)
    monkeypatch.setenv("MLFRAME_USABILITY_CORR_KERNEL", "fused")
    got = B._batch_pair_usability_corr_cuda_warp_typed(y, ops, a, b, np.asarray(forms), np.float32)
    assert got.shape == ref.shape
    assert np.allclose(got, ref, rtol=0.0, atol=1e-6)


def test_fused_is_the_default_and_the_env_switch_selects_the_generic_kernel(monkeypatch):
    """Both selections run and agree on the best form of every pair."""
    y, ops = _operands(seed=2)
    rng = np.random.default_rng(3)
    a = rng.integers(0, ops.shape[0], 200).astype(np.int64)
    b = rng.integers(0, ops.shape[0], 200).astype(np.int64)
    monkeypatch.delenv("MLFRAME_USABILITY_CORR_KERNEL", raising=False)
    default = B._batch_pair_usability_corr_cuda_warp_typed(y, ops, a, b, B.ALL_PAIR_FORM_IDS, np.float32)
    monkeypatch.setenv("MLFRAME_USABILITY_CORR_KERNEL", "warp")
    generic = B._batch_pair_usability_corr_cuda_warp_typed(y, ops, a, b, B.ALL_PAIR_FORM_IDS, np.float32)
    assert np.array_equal(default.argmax(axis=1), generic.argmax(axis=1))
    assert np.allclose(default, generic, atol=1e-6)
