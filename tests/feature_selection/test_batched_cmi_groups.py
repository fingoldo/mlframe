"""Grouped batched CMI: the numba twin and the segmented device path against a brute-force reference on tiny inputs."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_batched_cmi_groups import _SEG_KERNEL_CACHE, batched_cmi_groups_cpu, batched_cmi_groups_gpu


@pytest.fixture(autouse=True)
def _clear_seg_kernel_cache():
    """Empty the process-wide segmented-kernel cache after each test so no compiled kernel leaks between tests."""
    yield
    _SEG_KERNEL_CACHE.clear()


def _entropy_and_cells(keys: list, n: int) -> tuple[float, int]:
    """Plug-in entropy in nats and occupied-cell count of the joint keys, by a plain dictionary count."""
    counts = Counter(keys)
    return -sum((v / n) * np.log(v / n) for v in counts.values()), len(counts)


def _brute_cmi(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """CMI(x; y | z) with the Miller-Madow occupied-cell correction, written out cell by cell."""
    n = len(y)
    h_xz, k_xz = _entropy_and_cells(list(zip(x, z)), n)
    h_xyz, k_xyz = _entropy_and_cells(list(zip(x, y, z)), n)
    h_z, k_z = _entropy_and_cells(list(z), n)
    h_yz, k_yz = _entropy_and_cells(list(zip(y, z)), n)
    return max((h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) / (2.0 * n), 0.0)


def _groups(seed: int = 0, n: int = 240, kx: int = 4, ky: int = 3) -> tuple[list, np.ndarray]:
    """Three groups of candidate columns with their own conditioning codes, and the shared label codes."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, ky, n)
    groups = []
    for kz, m in ((2, 4), (5, 3), (3, 2)):
        z = rng.integers(0, kz, n)
        X = rng.integers(0, kx, (n, m))
        groups.append((X, z, kz))
    return groups, y


def _reference(groups: list, y: np.ndarray) -> np.ndarray:
    """Brute-force CMI of every column of every group, concatenated in group order."""
    out = [_brute_cmi(X[:, j], y, z) for X, z, _kz in groups for j in range(X.shape[1])]
    return np.asarray(out, dtype=np.float64)


def _cuda_ready() -> bool:
    """True when cupy imports and a CUDA device is visible."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def test_cpu_twin_matches_brute_force():
    """The numba twin reproduces the cell-by-cell CMI of every column of every group."""
    groups, y = _groups()
    got = batched_cmi_groups_cpu(groups, y, 4, 3)
    np.testing.assert_allclose(got, _reference(groups, y), rtol=0, atol=1e-12)


def test_cpu_twin_cards_are_the_occupied_cell_counts():
    """With return_cards each group carries its occupied-cell counts, the analytic-null inputs, equal to the brute-force counts."""
    groups, y = _groups(seed=3)
    cards = batched_cmi_groups_cpu(groups, y, 4, 3, return_cards=True)
    assert len(cards) == len(groups)
    assert len(cards) > 0  # the loop below must actually run
    for (X, z, _kz), (cmi, k_z, k_xz, k_yz, k_xyz) in zip(groups, cards):
        n = len(y)
        assert k_z == len(set(z.tolist()))
        assert k_yz == len(set(zip(y.tolist(), z.tolist())))
        m = X.shape[1]
        assert m > 0
        exp_xz = [len(set(zip(X[:, j].tolist(), z.tolist()))) for j in range(m)]
        exp_xyz = [len(set(zip(X[:, j].tolist(), y.tolist(), z.tolist()))) for j in range(m)]
        assert list(k_xz)[:m] == exp_xz
        assert list(k_xyz)[:m] == exp_xyz
        assert cmi.shape == (X.shape[1],) and n == len(y)


def test_empty_group_list_returns_an_empty_vector():
    """No groups, no values, on both paths."""
    y = np.zeros(5, dtype=np.int64)
    assert batched_cmi_groups_cpu([], y, 2, 2).size == 0


def test_device_path_matches_brute_force():
    """The segmented device launch reproduces the brute-force CMI of every column of every group."""
    if not _cuda_ready():
        pytest.skip("no CUDA device visible to cupy")
    groups, y = _groups(seed=1)
    got = batched_cmi_groups_gpu(groups, y, 4, 3)
    np.testing.assert_allclose(got, _reference(groups, y), rtol=0, atol=1e-10)


def test_device_column_blocks_do_not_change_the_values():
    """Cutting the columns into blocks of one, two or all columns gives the same vector: the blocks are only a memory bound."""
    if not _cuda_ready():
        pytest.skip("no CUDA device visible to cupy")
    groups, y = _groups(seed=2)
    whole = batched_cmi_groups_gpu(groups, y, 4, 3)
    for block in (1, 2):
        np.testing.assert_allclose(batched_cmi_groups_gpu(groups, y, 4, 3, block_cols=block), whole, rtol=0, atol=1e-12)


def test_device_path_agrees_with_the_cpu_twin_including_cards():
    """Values and occupied-cell counts from the device and from the numba twin are the same."""
    if not _cuda_ready():
        pytest.skip("no CUDA device visible to cupy")
    groups, y = _groups(seed=4)
    np.testing.assert_allclose(batched_cmi_groups_gpu(groups, y, 4, 3), batched_cmi_groups_cpu(groups, y, 4, 3), rtol=0, atol=1e-10)
    gpu_cards = batched_cmi_groups_gpu(groups, y, 4, 3, return_cards=True)
    cpu_cards = batched_cmi_groups_cpu(groups, y, 4, 3, return_cards=True)
    for (g_cmi, g_kz, g_kxz, g_kyz, g_kxyz), (c_cmi, c_kz, c_kxz, c_kyz, c_kxyz) in zip(gpu_cards, cpu_cards):
        np.testing.assert_allclose(g_cmi, c_cmi, rtol=0, atol=1e-10)
        assert g_kz == c_kz and g_kyz == c_kyz
        np.testing.assert_array_equal(g_kxz, c_kxz)
        np.testing.assert_array_equal(g_kxyz, c_kxyz)


def test_device_smem_and_global_xyz_paths_agree_with_the_cpu_twin():
    """Small cell counts take the shared-memory tile kernel, large ones the global-atomic kernel; both match the numba twin, for narrow code dtypes too."""
    if not _cuda_ready():
        pytest.skip("no CUDA device visible to cupy")
    rng = np.random.default_rng(7)
    n = 600
    for kx, ky, kz in ((4, 3, 3), (40, 12, 12)):  # 40*12*12 cells * 32 columns exceeds the shared-memory budget
        y = rng.integers(0, ky, n)
        groups = [(rng.integers(0, kx, (n, m)).astype(dt), rng.integers(0, kz, n).astype(dt), kz) for m, dt in ((5, np.uint8), (3, np.int32))]
        np.testing.assert_allclose(batched_cmi_groups_gpu(groups, y, kx, ky), batched_cmi_groups_cpu(groups, y, kx, ky), rtol=0, atol=1e-10)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_seg_entropy_fused_equals_the_reference_chain(monkeypatch, dtype):
    """The one-reduction entropy and the non-zero count give the reference chain's entropies (to rounding of the summation) and the same occupied-cell counts, empty rows included."""
    if not _cuda_ready():
        pytest.skip("no CUDA device visible to cupy")
    import cupy as cp

    from mlframe.feature_selection.filters import _fe_batched_cmi_groups as g

    rng = np.random.default_rng(5)
    counts = rng.integers(0, 40, size=(37, 300)) * (rng.random((37, 300)) < 0.4)
    counts[3] = 0
    counts[4, :] = 0
    counts[4, 7] = 1000
    dev = cp.asarray(counts.astype(dtype))
    n = int(counts.sum())
    monkeypatch.setenv("MLFRAME_SEG_ENTROPY_FUSED", "0")
    h_ref, k_ref = (cp.asnumpy(a) for a in g._seg_entropy(cp, dev, n))
    monkeypatch.setenv("MLFRAME_SEG_ENTROPY_FUSED", "1")
    h_got, k_got = (cp.asnumpy(a) for a in g._seg_entropy(cp, dev, n))
    np.testing.assert_allclose(h_got, h_ref, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(k_got, k_ref)
    assert k_got.dtype == k_ref.dtype and h_got.dtype == np.float64
