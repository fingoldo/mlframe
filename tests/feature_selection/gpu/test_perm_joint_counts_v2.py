"""Version 2 of the fused joint-count kernel (a block per candidate and G shuffles, byte-vector loads) builds the same tables as version 1, and the resident floor counts every shuffle of a candidate
chunk in one launch."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _permutation_null_joint_kernel as joint_kernel
from mlframe.feature_selection.filters import _permutation_null_resident as resident


def _v1(monkeypatch, x, yp, max_jc):
    """The tables of version 1 (``MLFRAME_PERM_JOINT_V2=0``) as a host array."""
    monkeypatch.setenv("MLFRAME_PERM_JOINT_V2", "0")
    out = cp.asnumpy(joint_kernel.perm_joint_counts(cp, x, yp, max_jc))
    monkeypatch.delenv("MLFRAME_PERM_JOINT_V2")
    return out


@pytest.mark.parametrize(
    "xdt,ydt,nbx,nby",
    [(np.uint8, np.uint8, 18, 2), (np.uint8, np.uint8, 128, 2), (np.uint8, np.uint8, 5, 7), (np.int16, np.int8, 40, 3), (np.uint16, np.uint8, 300, 2)],
)
@pytest.mark.parametrize("n", [1, 6, 4096, 4099, 70001])
@pytest.mark.parametrize("pb", [1, 3, 8, 13, 40])
def test_v2_tables_equal_v1(monkeypatch, xdt, ydt, nbx, nby, n, pb):
    """Byte codes with n a multiple of 4 (vector loads, up to the 256-cell lane limit), odd n (scalar tail), wider codes, and shuffle counts that leave a partial group: the tables of version 1."""
    rng = np.random.default_rng(n * 31 + pb)
    cc = 5
    max_jc = nbx * nby
    x = cp.asarray((rng.integers(0, nbx, (cc, n)) * nby).astype(xdt))
    yp = cp.asarray(rng.integers(0, nby, (pb, n)).astype(ydt))
    want = _v1(monkeypatch, x, yp, max_jc)
    joint_kernel._KERNELS_V2.clear()
    got = joint_kernel.perm_joint_counts(cp, x, yp, max_jc)
    assert joint_kernel._KERNELS_V2, "version 2 did not run"
    vec = [k[3] for k in joint_kernel._KERNELS_V2]
    assert vec == [x.dtype.itemsize == 1 and yp.dtype.itemsize == 1 and max_jc <= 256 and n % 4 == 0]
    np.testing.assert_array_equal(cp.asnumpy(got), want)
    assert int(want.sum()) == cc * pb * n


def test_resident_floor_counts_all_shuffles_of_a_chunk_in_one_launch(monkeypatch):
    """The fused kernel has no (cc, pb, n) intermediate, so the shuffle chunk is sized by the tables: 25 shuffles of 4 candidates are one counting call, not 25."""
    rng = np.random.default_rng(3)
    n, ncand, nperm, nby = 3000, 4, 25, 3
    y = rng.integers(0, nby, n).astype(np.int64)
    nbx = np.array([6, 8, 5, 7])
    scaled = np.concatenate([(rng.integers(0, int(b), n) * nby).astype(np.int64) for b in nbx])
    offsets = np.arange(ncand + 1, dtype=np.int64) * n
    joint_card = (nbx * nby).astype(np.int64)
    y_perms = np.stack([rng.permutation(y) for _ in range(nperm)]).astype(np.int64)
    monkeypatch.setattr(resident, "_PERMNULL_TILE_CELLS", ncand * n * 2)  # the old sizing would split the 25 shuffles into chunks of 2
    calls = []
    real = resident.perm_joint_counts
    monkeypatch.setattr(resident, "perm_joint_counts", lambda cp_, x, yp, mj: calls.append(int(yp.shape[0])) or real(cp_, x, yp, mj))
    got = resident.pooled_gain_floor_perms_cupy(scaled, offsets, joint_card, np.zeros(ncand), np.zeros(ncand), 1.0, y_perms, 1.0 / n)
    assert calls == [nperm]
    assert got.shape == (nperm,) and np.isfinite(got).all()
