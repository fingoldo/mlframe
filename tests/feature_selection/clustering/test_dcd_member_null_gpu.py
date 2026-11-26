"""Device twin of the grouped DCD member null: the number of draws at or above the observed value equals the host kernel's for every threshold, the choice goes through the kernel-tuning entry, and a device failure
hands the count back to the host (``None``)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._dynamic_cluster_discovery import _dcd_swap_null as N
from mlframe.feature_selection.filters._dynamic_cluster_discovery import _dcd_swap_null_gpu as G
from mlframe.feature_selection.filters.info_theory import entropy, merge_vars
from mlframe.feature_selection.filters._numba_utils import unpack_and_sort

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not G.__dict__.get("np") or not cp.cuda.is_available(), reason="no usable CUDA device")


def _inputs(n=20000, draws=40, nb=12, seed=3):
    """A member that carries signal about a near-distinct conditioning set, its shuffled draws and the hoisted entropies."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, nb, (n, 8)).astype(np.int32)
    data[:, 0] = np.clip((data[:, 1] + data[:, 2] + rng.integers(0, 3, n)) // 2, 0, nb - 1)
    nbins = np.full(8, nb, dtype=np.int64)
    z = np.arange(1, 6, dtype=np.int64)
    zc, fz, znc = merge_vars(data, z, None, nbins)
    yzc, fyz, yznc = merge_vars(data, unpack_and_sort(np.array([6], dtype=np.int64), z), None, nbins)
    col = data[:, 0].astype(np.int8)
    shuffles = np.empty((draws, n), dtype=np.int8)
    for b in range(draws):
        s = col.copy()
        rng.shuffle(s)
        shuffles[b] = s
    return shuffles, nb, zc, yzc, float(entropy(fz)), float(entropy(fyz)), int(znc), int(yznc)


def _host_count(shuffles, nb, zc, yzc, h_z, h_yz, znc, yznc, rel):
    """The host grouped kernel's count."""
    order_z, start_z = N._group_layout(zc.astype(np.int64), znc)
    order_yz, start_yz = N._group_layout(yzc.astype(np.int64), yznc)
    ks = np.arange(shuffles.shape[1] + 1, dtype=np.float64)
    return int(N._member_null_cmi_prange_grouped(shuffles, nb, order_z, start_z, order_yz, start_yz, ks * np.log(np.maximum(ks, 1.0)), h_z, h_yz, rel))


def test_the_device_count_equals_the_host_count_for_every_threshold():
    """Thresholds below the null, inside it and above it, each off any draw's value."""
    shuffles, nb, zc, yzc, h_z, h_yz, znc, yznc = _inputs()
    vals = [float(N.conditional_mi_col(shuffles[b].astype(np.int64), nb, zc.astype(np.int64), znc, yzc.astype(np.int64), yznc, h_z, h_yz)) for b in range(shuffles.shape[0])]
    for rel in (0.0, float(np.quantile(vals, 0.25)) + 1e-9, float(np.quantile(vals, 0.5)) + 1e-9, float(np.quantile(vals, 0.9)) + 1e-9, max(vals) + 1.0):
        dev = G.exceed_count_gpu(shuffles, nb, zc, yzc, h_z, h_yz, rel)
        assert dev == _host_count(shuffles, nb, zc, yzc, h_z, h_yz, znc, yznc, rel), rel


def test_a_block_smaller_than_the_draws_gives_the_same_count(monkeypatch):
    """With the room cut so that one draw is a block, the count is unchanged (the blocks are summed)."""
    shuffles, nb, zc, yzc, h_z, h_yz, _, _ = _inputs(draws=12)
    from mlframe.feature_selection.filters import _device_sort_safe as S

    full = G.exceed_count_gpu(shuffles, nb, zc, yzc, h_z, h_yz, 0.0)
    monkeypatch.setattr(S, "device_room", lambda cp_: 4 * shuffles.shape[1] * G._BYTES_PER_ELEMENT)
    assert G.exceed_count_gpu(shuffles, nb, zc, yzc, h_z, h_yz, 0.0) == full == 12


def test_a_device_failure_returns_none_so_the_host_counts(monkeypatch):
    """Any exception inside the device path is swallowed (logged once) and ``None`` tells the caller to run the host kernel."""
    shuffles, nb, zc, yzc, h_z, h_yz, _, _ = _inputs(draws=4)
    from mlframe.feature_selection.filters._dynamic_cluster_discovery import _dcd_swap_null_gpu as F

    monkeypatch.setattr(F, "_rows_entropy", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fault")))
    assert G.exceed_count_gpu(shuffles, nb, zc, yzc, h_z, h_yz, 0.0) is None


def test_the_choice_follows_the_floor_the_environment_and_the_tuning_entry(monkeypatch):
    """No entry: the work (rows x draws) against ``DEVICE_FALLBACK_ROWS``; ``MLFRAME_DCD_NULL_DEVICE`` is not read by the pairs chooser, the entry's ``choose`` is."""
    monkeypatch.setattr(G, "_SPEC", None)
    assert G.member_null_device_chosen(500_000, 199) and not G.member_null_device_chosen(2_000, 10)

    class Spec:
        """A tuning entry that always answers the host."""

        def choose(self, **dims):
            """The host."""
            return "host"

    monkeypatch.setattr(G, "_SPEC", Spec())
    assert not G.member_null_device_chosen(500_000, 199)
