"""The v5 family null kernel (several permutations a block): bit for bit the v2 kernel's MI matrix, picked by the launcher where it is the faster one."""

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]


@pytest.mark.parametrize("n_y,n,ncols,nperm", [(2, 3000, 300, 41), (3, 2000, 70, 17), (5, 1000, 33, 9)])
def test_v5_bit_identical_to_v2(monkeypatch, n_y, n, ncols, nperm):
    """The v5 kernel (several permutations a block) gives the v2 kernel's MI matrix bit for bit, and the launcher picks it where it applies."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _family_maxt_cuda_bits as FB
    from mlframe.feature_selection.filters._family_maxt_null_v2_njit import bitset_groups, label_bitsets_batch, xlogx_table

    rng = np.random.default_rng(n_y)
    nx = rng.integers(9, 21, ncols).astype(np.int64)  # wider than the tables v3 keeps
    cols = (rng.random((ncols, n)) * nx[:, None]).astype(np.int64)
    y = rng.integers(0, n_y, n)
    perms = np.stack([rng.permutation(y) for _ in range(nperm)]).astype(np.int64)
    words = (n + 63) // 64
    _, c_a_h, px_h, groups = bitset_groups(cols, nx)
    assert len(groups) == 1
    _, _, bits_h = groups[0]
    cap = int(bits_h.shape[1])
    bits = cp.ascontiguousarray(cp.asarray(bits_h).transpose(1, 2, 0))
    cls = cp.asarray(label_bitsets_batch(perms, n_y, words))
    table = cp.asarray(xlogx_table(n))
    const_b = table[n] - table[cp.asarray(np.bincount(y, minlength=n_y))].sum() + cp.zeros(nperm)
    args = (bits, cp.asarray(nx), cp.asarray(c_a_h), cp.asarray(px_h), const_b, ncols)

    def run(v5: str):
        """The (nperm, ncols) MI matrix with v5 on or off."""
        monkeypatch.setenv("MLFRAME_FAMILY_BITS_V5", v5)
        out = cp.empty((nperm, ncols), dtype=cp.float64)
        launch = FB.family_null_launcher(cp, n_y, words, table, cls, n, cap, nperm)
        launch(*args, out)
        return launch.__name__, cp.asnumpy(out)

    name5, m5 = run("1")
    name2, m2 = run("0")
    assert name5 == "launch_v5"  # every shape here holds at least two permutations of class words in shared memory
    assert name2 != "launch_v5"
    assert np.array_equal(m5, m2)


def test_launcher_keeps_v3_for_small_tables(monkeypatch):
    """v3 keeps the tables of at most ``_V3_OVER_V5_CELLS`` cells (its register counters win there); a wider table goes to v5."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _family_maxt_cuda_bits as FB

    monkeypatch.delenv("MLFRAME_FAMILY_BITS_V5", raising=False)
    monkeypatch.delenv("MLFRAME_FAMILY_BITS_V3", raising=False)
    n, nperm, words = 3000, 8, (3000 + 63) // 64
    table = cp.zeros(n + 1)
    cls = cp.zeros((nperm, 2, words), dtype=cp.uint64)
    assert FB.family_null_launcher(cp, 2, words, table, cls, n, FB._V3_OVER_V5_CELLS, nperm).__name__ == "launch_v3"
    assert FB.family_null_launcher(cp, 2, words, table, cls, n, FB._V3_OVER_V5_CELLS + 4, nperm).__name__ == "launch_v5"
    monkeypatch.setenv("MLFRAME_FAMILY_BITS_V5", "0")
    assert FB.family_null_launcher(cp, 2, words, table, cls, n, FB._V3_OVER_V5_CELLS + 4, nperm).__name__ == "launch_v3"
