"""The device batch draws of the single-column credit test agree with the host batch for the same sign matrix."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _unary_credit_stats as S
from mlframe.feature_selection.filters._unary_credit_stats_gpu import column_draw_stats_dev


def _case(seed=4, n=1200):
    """A column, two other columns and a target with a cube-root effect, for the draws."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 4.0, n)
    others = [rng.standard_normal(n), rng.standard_normal(n)]
    y = np.cbrt(x) + 0.4 * others[0] + 0.1 * rng.standard_normal(n)
    return x, y, others


@pytest.mark.parametrize("seed", [4, 9])
def test_device_batch_equals_host_batch_for_the_same_signs(seed):
    """Max over the gated forms and the omnibus statistic of each draw equal the host ``draw_stats`` for identical signs."""
    x, y, others = _case(seed=seed)
    n = x.shape[0]
    forms = S.candidate_forms(x, S.CANDIDATES)
    q = S._orthonormal_design([*others, np.asarray(x, dtype=np.float64)], n)
    yc = np.asarray(y, dtype=np.float64)
    r = yc - q @ (q.T @ yc)
    partialled = S._partialled(forms, x, q)
    curvature = S.curvature_basis(x, q)
    gate = S.gate_mask(forms)
    signs = np.random.default_rng(seed + 1).choice([-1.0, 1.0], size=(n, 40))

    block = r[:, None] * signs
    block = block - q @ (q.T @ block)
    s = S._scores(forms, x, q, block, partialled)
    null_gains = s[1:] - s[0][None, :]
    host_max = null_gains[gate].max(axis=0)
    if curvature.shape[1]:
        host_omn = ((curvature.T @ block) ** 2).sum(axis=0) / np.maximum(np.einsum("ij,ij->j", block, block), 1e-300)
    else:
        host_omn = np.zeros(40)

    draw = column_draw_stats_dev(partialled, q, r, curvature, gate, seed=0)
    dev_max, dev_omn = draw(40, signs=signs)
    # the device draw runs at the criterion dtype: float32 by default (rounding of about 1e-6 relative, selection unchanged on the 10000x5 fit),
    # float64 when MLFRAME_CRIT_DTYPE_RELAXED=0
    from mlframe.feature_selection.filters._fe_gpu_batch._devices import crit_float_dtype

    tol = 1e-5 if crit_float_dtype() is cp.float32 else 1e-9
    np.testing.assert_allclose(dev_max, host_max, rtol=tol, atol=1e-12)
    np.testing.assert_allclose(dev_omn, host_omn, rtol=tol, atol=1e-12)
