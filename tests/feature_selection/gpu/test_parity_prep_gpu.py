"""The device parity preparation equals the host grid quantiles and raw MI, and the njit twin."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def test_device_block_equals_host_and_twin():
    """Continuous, few-level, two-valued, heavily tied and non-finite columns: quantiles, raw MI and the finiteness flag agree."""
    from mlframe.feature_selection.filters._parity_fe import _dense_codes, _parity_grid, _raw_mi
    from mlframe.feature_selection.filters._parity_prep_gpu import parity_prep_block, parity_prep_njit

    rng = np.random.default_rng(6)
    n = 20001
    u = rng.standard_normal(n).astype(np.float32)
    y = (np.sin(2 * u) + 0.3 * rng.standard_normal(n) > 0).astype(np.int64)
    cols = [
        u,
        np.round(u * 2).astype(np.float32),
        (u > 0).astype(np.float32),
        np.round(u * 40).astype(np.float32),
        np.abs(u) ** 3,
        rng.random(n).astype(np.float32),
    ]
    heavy = np.zeros(n, dtype=np.float32)
    heavy[:300] = rng.standard_normal(300).astype(np.float32)
    cols.append(heavy)
    bad = u.copy()
    bad[5] = np.nan
    cols.append(bad)
    yc = _dense_codes(y)
    lo, hi, mi, fin = parity_prep_block(cols, yc)
    assert list(fin) == [True] * 7 + [False]
    for j, v in enumerate(cols[:7]):
        grid = _parity_grid(v)
        qlo, qhi = np.nanquantile(v.astype(np.float64), [0.01, 0.99])
        assert lo[j] == pytest.approx(qlo, rel=1e-12, abs=1e-12), j
        assert hi[j] == pytest.approx(qhi, rel=1e-12, abs=1e-12), j
        assert mi[j] == pytest.approx(_raw_mi(v, y), rel=1e-9, abs=1e-12), j
        twin = parity_prep_njit(v, yc, int(yc.max()) + 1)
        assert twin[2] == pytest.approx(mi[j], rel=1e-9, abs=1e-12), j
        assert twin[0] == pytest.approx(lo[j], rel=1e-12, abs=1e-12) and twin[1] == pytest.approx(hi[j], rel=1e-12, abs=1e-12)
        assert (grid.size > 0) == (hi[j] > lo[j])


def test_oom_retries_a_narrower_block_on_the_device(monkeypatch):
    """A block that hits the pool limit is retried with half the columns, and the result equals the unconstrained one."""
    from mlframe.feature_selection.filters import _parity_prep_gpu as mod
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _heldout_gate_gpu as gate

    rng = np.random.default_rng(1)
    n = 5000
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(6)]
    yc = (cols[0] > 0).astype(np.int64)
    want = mod.parity_prep_block(cols, yc)
    real = gate._sorted_keys
    calls = []

    def flaky(cpx, block, ycls, **_kwargs):
        """The real sort, but a block wider than two columns hits the pool limit."""
        calls.append(int(block.shape[0]))
        if block.shape[0] > 2:
            raise cpx.cuda.memory.OutOfMemoryError(1, 1)
        return real(cpx, block, ycls, **_kwargs)

    monkeypatch.setattr(gate, "_sorted_keys", flaky)
    got = mod.parity_prep_block(cols, yc)
    assert got is not None and max(calls) > 2 and calls[-1] <= 2
    assert len(want) == len(got) > 0
    for a, b in zip(want, got):
        assert np.array_equal(a, b)
