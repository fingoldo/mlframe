"""Non-polynomial bases are built in one group per basis whatever the heavy-tail verdict of their columns."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gpu_resident_basis as rb


def test_one_nonpoly_launch_group_and_same_cells(monkeypatch) -> None:
    """Heavy and light columns share one ``nonpoly_block_gpu`` call and every cell equals the one built from its column alone."""
    r = np.random.default_rng(0)
    n = 3000
    x = r.normal(size=(n, 6))
    x[:, 1] = r.standard_cauchy(n)
    x[:, 4] = r.standard_cauchy(n)
    M = cp.asarray(x.astype(np.float32))
    calls = []
    real = rb.nonpoly_block_gpu

    def spy(c, m, basis, degrees, **_kwargs):
        """Record the width of each call."""
        calls.append(int(m.shape[1]))
        return real(c, m, basis, degrees, **_kwargs)

    monkeypatch.setattr(rb, "nonpoly_block_gpu", spy)
    cand, meta = rb._gpu_evaluate_basis_matrix(cp, M, ["fourier"] * 6, [1, 2, 3], robust_axis=True)
    assert calls == [6]
    for k, (ci, _b, d) in enumerate(meta):
        solo, smeta = real(cp, M[:, [ci]], "fourier", [1, 2, 3])
        pos = next(i for i, (_c, dd) in enumerate(smeta) if dd == d)
        np.testing.assert_array_equal(cp.asnumpy(cand[:, k]), cp.asnumpy(solo[:, pos]))
