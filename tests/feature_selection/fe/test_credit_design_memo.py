"""The target-free part of a partner design is computed once for two targets (the dry runs of the target-link choice)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _unary_credit_design_gpu as D


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        cp.zeros(1)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="needs a CUDA device")


def test_second_target_reuses_the_blocks_and_gets_its_own_residual():
    """Same column, mains, basis and forms with another target: one memo entry, equal blocks, the residual of the new target."""
    from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms

    rng = np.random.default_rng(0)
    n = 3000
    x = rng.uniform(0.5, 3.0, n)
    mains = [rng.uniform(0.5, 3.0, n) for _ in range(2)]
    basis = np.column_stack([np.sin((j + 1) * mains[0]) for j in range(6)])
    forms = candidate_forms(x)[:4]
    y1 = rng.normal(size=n)
    y2 = rng.normal(size=n)
    D._DESIGN_MEMO.clear()
    q1, r1, b1 = D.design_arrays_device(x, y1, mains, basis, forms)
    assert len(D._DESIGN_MEMO) == 1
    q2, r2, b2 = D.design_arrays_device(x, y2, mains, basis, forms)
    assert len(D._DESIGN_MEMO) == 1
    q1, q2 = D.host_array(q1), D.host_array(q2)  # the design stays on the card; a host reader takes a copy
    np.testing.assert_array_equal(q1, q2)
    for u, v in zip(D.host_blocks(b1), D.host_blocks(b2)):
        np.testing.assert_array_equal(u, v)
    assert not np.allclose(r1, r2)
    # the residual of the second target is the projection of y2 off q0, as a fresh computation gives it
    np.testing.assert_allclose(r2, y2 - q2 @ (q2.T @ y2), atol=5e-4)


def test_another_form_set_of_the_same_partner_reads_no_second_residual():
    """The residual does not depend on the forms: a second form set of the same column, mains, basis and target copies no residual back and returns the same values."""
    from mlframe.feature_selection.filters._gpu_strict_fe import residency_audit
    from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms

    rng = np.random.default_rng(1)
    n = 3000
    x = rng.uniform(0.5, 3.0, n)
    mains = [rng.uniform(0.5, 3.0, n)]
    basis = np.column_stack([np.cos((j + 1) * mains[0]) for j in range(5)])
    forms = candidate_forms(x)
    y = rng.normal(size=n)
    _, r1, _ = D.design_arrays_device(x, y, mains, basis, forms[:3])
    with residency_audit() as rep:
        _, r2, _ = D.design_arrays_device(x, y, mains, basis, forms[3:6])
    assert len(D._DESIGN_MEMO) == 2  # two designs: the blocks differ
    np.testing.assert_array_equal(r1, r2)
    assert "credit_residual_host" not in rep.tagged, rep.tagged
