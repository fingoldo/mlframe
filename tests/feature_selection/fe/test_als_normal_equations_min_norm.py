"""The singular-normal-matrix fallback of the resident ALS solve is the minimum-norm solution of ``lstsq`` on the design, at the cost of a d x d eigendecomposition."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters.hermite_fe._hermite_prewarp_gpu_resident import _normal_equations_min_norm


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        cp.zeros(1)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="needs a CUDA device")


@pytest.mark.parametrize("rank", [3, 5, 6])
def test_matches_lstsq_on_rank_deficient_and_full_rank_designs(rank):
    """Collinear columns (rank 3 and 5 of 6) and a full-rank design: the same coefficients as ``lstsq(B, b)``."""
    rng = np.random.default_rng(rank)
    n, d = 5000, 6
    base = rng.normal(size=(n, rank))
    B = np.hstack([base, base[:, : d - rank] @ rng.normal(size=(d - rank, d - rank))]) if rank < d else base
    b = B @ rng.normal(size=d) + 0.1 * rng.normal(size=n)
    Bg, bg = cp.asarray(B), cp.asarray(b)
    ref = cp.linalg.lstsq(Bg, bg, rcond=None)[0]
    got = _normal_equations_min_norm(cp, Bg.T @ Bg, Bg.T @ bg, n)
    np.testing.assert_allclose(cp.asnumpy(got), cp.asnumpy(ref), atol=1e-9)
