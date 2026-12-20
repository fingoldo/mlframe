"""The family gate packs its bit sets with ``pack_bins_multi_wpt`` (several 64-row words a thread, the bin counts added to ``px`` once a thread); the per-word kernel stays
behind ``MLFRAME_PACK_WPT=0``. Both write the same bits, the same level counts and the same occupied-level counts."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _family_maxt_gate_device as D


def _groups(route: str, devs: list, y: np.ndarray, monkeypatch) -> tuple:
    """``(kernels launched, [(bits, px) of every group], occupied counts)`` of a family built on ``route``."""
    monkeypatch.setenv("MLFRAME_PACK_WPT", route)
    ran = []
    real = D.block_size_for

    def spy(fn, **kw):
        """The real block-size choice, recording the kernel it was asked for."""
        ran.append(getattr(fn, "name", None))
        return real(fn, **kw)

    monkeypatch.setattr(D, "block_size_for", spy)
    fam = D._FamilyOnDevice(cp, devs, y, 2)
    monkeypatch.setattr(D, "block_size_for", real)
    return ran, [(cp.asnumpy(bits), cp.asnumpy(px)) for _g0, _g1, bits, px, _ca in fam.groups], fam.nx_occ


@pytest.mark.parametrize("n,top", [(64, 4), (64 * 8 * 3 + 17, 10), (20011, 7), (5000, 40)])
def test_word_groups_pack_what_the_per_word_kernel_packs(n, top, monkeypatch):
    """Row counts that end inside a word and inside a group of words, and more bins than one tile holds: equal bits, counts and occupancy, the new kernel launched."""
    rng = np.random.default_rng(n + top)
    y = rng.integers(0, 2, n).astype(np.int64)
    devs = [cp.asarray(rng.integers(0, top, (n, w)).astype(np.int8)) for w in (3, 7, 1, 12)]
    ran_new, new, occ_new = _groups("1", devs, y, monkeypatch)
    ran_old, old, occ_old = _groups("0", devs, y, monkeypatch)
    assert "pack_bins_multi_wpt" in ran_new and "pack_bins_multi_wpt" not in ran_old
    assert len(new) == len(old) >= 1
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(new, old))
    assert np.array_equal(occ_new, occ_old)
