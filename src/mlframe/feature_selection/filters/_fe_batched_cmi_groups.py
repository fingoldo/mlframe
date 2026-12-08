"""The batched CMI of SEVERAL conditioning codes in one device workload and one read, with a numba CPU twin.

``batched_cmi_gpu`` scores the columns of one candidate matrix against one conditioning code ``z``: about a dozen blocking reads per call. A caller with many groups of candidates,
each group with its own ``z``, paid those reads once per group. Here the groups are concatenated into column blocks (``block_cols`` columns each, bounded by the device memory),
and one segmented RawKernel launch per block counts the four joint histograms of every column at once: ``z``, ``(y, z)``, ``(x, z)`` and ``(x, y, z)``. The entropies and the occupied
cell counts are then reduced on the device, and one read returns the values of all groups, in the order of the groups and of the columns.

``batched_cmi_groups_cpu`` is the numba twin: the same plug-in and Miller-Madow assembly, one column at a time on the host.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

import numpy as np
from numba import njit
from pyutilz.performance.kernel_tuning.registry import kernel_tuner

#: Bytes of the device histograms one column block may take (the largest is the ``(x, y, z)`` one, ``B * kx * ky * kz`` int32 cells).
_BLOCK_HIST_BYTES = 256 * 1024 * 1024
_THREADS = 256

# One thread per (row, column) of the block: four atomic increments into the per-column histograms. The codes are ``{XT}`` (int64 here), the counts ``int``.
_SEG_COUNT_SRC = r"""
extern "C" __global__ void seg_joint_counts(const {XT}* __restrict__ X, const {XT}* __restrict__ Z, const {XT}* __restrict__ Y,
                                            int* __restrict__ c_z, int* __restrict__ c_yz, int* __restrict__ c_xz, int* __restrict__ c_xyz,
                                            const long long n, const int B, const int kx, const int ky, const int kzm)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n * (long long)B) return;
    long long i = t / B;
    long long c = t % B;
    long long x = (long long)X[t];
    long long z = (long long)Z[t];
    long long y = (long long)Y[i];
    atomicAdd(&c_z[c * kzm + z], 1);
    atomicAdd(&c_yz[(c * ky + y) * kzm + z], 1);
    atomicAdd(&c_xz[(c * kx + x) * kzm + z], 1);
    atomicAdd(&c_xyz[((c * kx + x) * ky + y) * kzm + z], 1);
}
"""

_SEG_KERNEL_CACHE: dict[str, Any] = {}
_SEG_KERNEL_CACHE_LOCK = threading.Lock()  # guards the whole get-or-compile sequence of _SEG_KERNEL_CACHE


def _seg_count_kernel(cp: Any) -> Any:
    """The segmented joint-histogram RawKernel, compiled once per process."""
    with _SEG_KERNEL_CACHE_LOCK:
        if "seg" not in _SEG_KERNEL_CACHE:
            _SEG_KERNEL_CACHE["seg"] = cp.RawKernel(_SEG_COUNT_SRC.replace("{XT}", "long long"), "seg_joint_counts")
        return _SEG_KERNEL_CACHE["seg"]


def _host(a: Any) -> np.ndarray:
    """A host ndarray of ``a`` (a device array is copied to the host, anything else is converted)."""
    get = getattr(a, "get", None)
    return np.asarray(get() if callable(get) else a)


@njit(cache=False)
def _ent_and_cells(counts: np.ndarray, inv_n: float) -> tuple[float, int]:
    """Plug-in entropy in nats and the occupied-cell count of one histogram."""
    h = 0.0
    k = 0
    for v in counts:
        if v > 0:
            p = v * inv_n
            h -= p * np.log(p)
            k += 1
    return h, k


@njit(cache=False)
def _grouped_cmi_njit(X: np.ndarray, Z: np.ndarray, y: np.ndarray, kx: int, ky: int, kzm: int) -> np.ndarray:
    """CMI and cell counts of every column: ``X`` and ``Z`` are ``(n, M)`` codes (``Z`` the conditioning code of the column's group), ``y`` ``(n,)``.

    Returns a ``(M, 5)`` float64 array ``[cmi, k_z, k_xz, k_yz, k_xyz]`` with the same Miller-Madow assembly as the device path.  # Intentional float64: exact statistic/count accumulator, kept in double
    """
    n, M = X.shape
    inv_n = 1.0 / max(1, n)
    out = np.zeros((M, 5), dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    for c in range(M):
        c_z = np.zeros(kzm, dtype=np.int64)
        c_yz = np.zeros(ky * kzm, dtype=np.int64)
        c_xz = np.zeros(kx * kzm, dtype=np.int64)
        c_xyz = np.zeros(kx * ky * kzm, dtype=np.int64)
        for i in range(n):
            x = X[i, c]
            z = Z[i, c]
            yy = y[i]
            c_z[z] += 1
            c_yz[yy * kzm + z] += 1
            c_xz[x * kzm + z] += 1
            c_xyz[(x * ky + yy) * kzm + z] += 1
        h_z, k_z = _ent_and_cells(c_z, inv_n)
        h_yz, k_yz = _ent_and_cells(c_yz, inv_n)
        h_xz, k_xz = _ent_and_cells(c_xz, inv_n)
        h_xyz, k_xyz = _ent_and_cells(c_xyz, inv_n)
        cmi = (h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) / (2.0 * max(1, n))
        out[c, 0] = max(cmi, 0.0)
        out[c, 1] = k_z
        out[c, 2] = k_xz
        out[c, 3] = k_yz
        out[c, 4] = k_xyz
    return out


def _assemble_groups(groups: Sequence[tuple[Any, Any, int]], flat: np.ndarray, return_cards: bool) -> Any:
    """Flat ``(M, 5)`` column results (groups concatenated) to the return value of the batched functions."""
    if not return_cards:
        return np.ascontiguousarray(flat[:, 0], dtype=np.float64)  # Intentional float64: CMI statistic vector
    result = []
    offset = 0
    for x_cols, _z, _kz in groups:
        m = int(x_cols.shape[1]) if getattr(x_cols, "ndim", 1) == 2 else 1
        part = flat[offset : offset + m]
        offset += m
        k_z = int(part[0, 1]) if m else 0
        k_yz = int(part[0, 3]) if m else 0
        result.append((part[:, 0].copy(), k_z, part[:, 2].astype(np.int64), k_yz, part[:, 4].astype(np.int64)))
    return result


def batched_cmi_groups_cpu(groups: "Sequence[tuple[Any, Any, int]]", y: Any, kx: int, ky: int, return_cards: bool = False) -> Any:
    """Host (numba) twin of :func:`batched_cmi_groups_gpu`: the same values, computed one column at a time on the CPU.

    ``groups`` is ``[(x_cols (n, m) codes, z (n,) codes, kz), ...]``. Returns the CMI vector in nats of every column of every group, concatenated in the order of the
    groups; with ``return_cards`` a list with one ``(cmi (m,), k_z, k_xz (m,), k_yz, k_xyz (m,))`` per group.
    """
    if not groups:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: CMI statistic vector
    cols, zs, gidx = [], [], []
    y_host = np.asarray(_host(y)).ravel().astype(np.int64)
    n = int(y_host.size)
    kzm = max(1, max(int(kz) for _x, _z, kz in groups))
    for g, (x_cols, z, _kz) in enumerate(groups):
        x2 = _host(x_cols).astype(np.int64).reshape(n, -1)
        cols.append(x2)
        zs.append(np.repeat(_host(z).astype(np.int64).ravel()[:, None], x2.shape[1], axis=1))
        gidx.extend([g] * x2.shape[1])
    X = np.ascontiguousarray(np.concatenate(cols, axis=1))
    Z = np.ascontiguousarray(np.concatenate(zs, axis=1))
    flat = _grouped_cmi_njit(X, Z, y_host, int(kx), int(ky), kzm)
    return _assemble_groups(groups, flat, return_cards)


def _seg_entropy(cp: Any, counts: Any, n: int) -> "tuple[Any, Any]":
    """``(entropy, occupied cells)`` of each row of a ``(B, S)`` count matrix, both device vectors ``(B,)``."""
    c = counts.astype(cp.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    p = c * (1.0 / float(max(1, n)))
    occupied = c > 0
    h = -cp.where(occupied, p * cp.log(cp.where(occupied, p, 1.0)), 0.0).sum(axis=1)
    return h, occupied.sum(axis=1)


def _block_width(n: int, kx: int, ky: int, kzm: int, m_total: int) -> int:
    """Columns per device block: the largest ``(x, y, z)`` histogram (int32) of a block fits ``_BLOCK_HIST_BYTES``."""
    per_col = 4 * max(1, kx * ky * kzm)
    return max(1, min(m_total, _BLOCK_HIST_BYTES // per_col))


def batched_cmi_groups_gpu(groups: "Sequence[tuple[Any, Any, int]]", y: Any, kx: int, ky: int, return_cards: bool = False,
                           block_cols: "int | None" = None) -> Any:
    """``CMI(x; y | z)`` in nats (Miller-Madow plug-in, the value of ``batched_cmi_gpu`` per column) of every column of every group, concatenated in the order of the groups.

    ``groups`` is ``[(x_cols (n, m) codes, z (n,) codes, kz), ...]``: the candidate codes of the group, its conditioning code and the level count of ``z``; ``kx`` / ``ky`` are the
    level counts of the candidate codes and of ``y`` for all groups. The codes must be non-negative and below their level counts (the caller checks them: no range guard runs here).
    The columns of all groups are cut into column blocks of ``block_cols`` (default: the widest block whose histograms fit ``_BLOCK_HIST_BYTES``), and each block is one segmented
    launch of ``seg_joint_counts``. Returns a host double vector; with ``return_cards`` a list with one ``(cmi (m,), k_z, k_xz (m,), k_yz, k_xyz (m,))`` per group (the occupied-cell
    counts of the analytic null, the form of ``batched_cmi_gpu(..., return_cards=True)``) from the same reads.
    """
    import cupy as cp

    from ._fe_batched_mi import _device_code_matrix, _device_label_codes

    if not groups:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: CMI statistic vector
    first = _device_code_matrix(cp, groups[0][0])
    n = int(first.shape[0])
    dy = _device_label_codes(cp, y, n)
    kzs = [max(1, int(kz)) for _x, _z, kz in groups]
    kzm = max(kzs)
    dz_all = cp.stack([_device_z(cp, z, n) for _x, z, _kz in groups], axis=1)  # (n, G) conditioning codes, one column per group
    xs, gidx = [], []
    for g, (x_cols, _z, _kz) in enumerate(groups):
        X = first if g == 0 else _device_code_matrix(cp, x_cols)
        xs.append(X.astype(cp.int64, copy=False))
        gidx.extend([g] * int(X.shape[1]))
    Xall = cp.ascontiguousarray(cp.concatenate(xs, axis=1))
    m_total = int(Xall.shape[1])
    gidx_dev = cp.asarray(np.asarray(gidx, dtype=np.int64))
    B = int(block_cols) if block_cols is not None else _block_width(n, int(kx), int(ky), kzm, m_total)
    kern = _seg_count_kernel(cp)
    nf = float(max(1, n))
    cmi_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: CMI statistic vector
    kz_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: counts are exact in double
    kxz_all = np.zeros(m_total, dtype=np.float64)
    kyz_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    kxyz_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    for c0 in range(0, m_total, B):
        c1 = min(m_total, c0 + B)
        b = c1 - c0
        Xb = cp.ascontiguousarray(Xall[:, c0:c1]).ravel()
        Zb = cp.ascontiguousarray(dz_all[:, gidx_dev[c0:c1]]).ravel()
        c_z = cp.zeros((b, kzm), dtype=cp.int32)
        c_yz = cp.zeros((b, int(ky) * kzm), dtype=cp.int32)
        c_xz = cp.zeros((b, int(kx) * kzm), dtype=cp.int32)
        c_xyz = cp.zeros((b, int(kx) * int(ky) * kzm), dtype=cp.int32)
        threads = (n * b + _THREADS - 1) // _THREADS
        kern((threads,), (_THREADS,), (Xb, Zb, dy, c_z, c_yz, c_xz, c_xyz, np.int64(n), np.int32(b), np.int32(kx), np.int32(ky), np.int32(kzm)))  # launch-ok: elementwise count kernel, one thread per (row, column) with a bounds return and 4 atomics; the block size only affects occupancy, not correctness, and 256 is a valid block size on every CUDA device
        h_z, k_z = _seg_entropy(cp, c_z, n)
        h_yz, k_yz = _seg_entropy(cp, c_yz, n)
        h_xz, k_xz = _seg_entropy(cp, c_xz, n)
        h_xyz, k_xyz = _seg_entropy(cp, c_xyz, n)
        # the assembly of ``_cmi_assemble``: max((h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) / 2n, 0)
        cmi = cp.maximum((h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) * (1.0 / (2.0 * nf)), 0.0)
        cmi_all[c0:c1] = cp.asnumpy(cmi.astype(cp.float64))  # Intentional float64: exact statistic/count accumulator, kept in double
        kz_all[c0:c1] = cp.asnumpy(k_z.astype(cp.float64))  # Intentional float64: exact statistic/count accumulator, kept in double
        kxz_all[c0:c1] = cp.asnumpy(k_xz.astype(cp.float64))  # Intentional float64: exact statistic/count accumulator, kept in double
        kyz_all[c0:c1] = cp.asnumpy(k_yz.astype(cp.float64))  # Intentional float64: exact statistic/count accumulator, kept in double
        kxyz_all[c0:c1] = cp.asnumpy(k_xyz.astype(cp.float64))  # Intentional float64: exact statistic/count accumulator, kept in double
    flat = np.stack([cmi_all, kz_all, kxz_all, kyz_all, kxyz_all], axis=1)
    return _assemble_groups(groups, flat, return_cards)


def _device_z(cp: Any, z: Any, n: int) -> Any:
    """The ``(n,)`` int64 device conditioning code of one group."""
    if isinstance(z, cp.ndarray):
        return z.astype(cp.int64, copy=False).ravel()
    return cp.asarray(np.asarray(z).ravel().astype(np.int64))


_SWEEP_N_ROWS = (2_000, 20_000, 100_000)
_SWEEP_N_COLS = (8, 64)
_SWEEP_GROUPS = 3
_SALT = 1  # bump on any numerics or grid change to invalidate the stale per-host cache


def _make_sweep_inputs(cell: dict) -> tuple:
    """Random codes for one (n_rows, n_cols) grid cell: ``_SWEEP_GROUPS`` groups of ``n_cols`` candidates each, with 4 x 3 levels and 2 to 5 conditioning levels."""
    rng = np.random.default_rng(0)
    n = int(cell["n_rows"])
    m = int(cell["n_cols"])
    y = rng.integers(0, 3, n)
    groups = [(rng.integers(0, 4, (n, m)), rng.integers(0, kz, n), kz) for kz in (2, 3, 5)[:_SWEEP_GROUPS]]
    return groups, y, 4, 3


def _run_batched_cmi_groups_sweep() -> list:
    """Full (n_rows x n_cols) grid sweep of the numba twin against the device segmented path, one region per cell with the fastest equivalent backend."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants = {"cpu": batched_cmi_groups_cpu, "cupy": batched_cmi_groups_gpu}
    return sweep_backend_grid(
        variants,
        {"n_rows": list(_SWEEP_N_ROWS), "n_cols": list(_SWEEP_N_COLS)},
        _make_sweep_inputs,
        reference="cpu",
        repeats=3,
        equiv_rtol=1e-9,
        equiv_atol=1e-12,
    )


# Register with the kernel-tuning registry so retune_all / mlframe-tune-kernels discover and batch-tune batched_cmi_groups. GPU-capable (cupy backend).
# The registry's code version hashes ``variant_fns + extra_fns + salt``: the device path and the numba kernel join it through ``extra_fns``, so an edit to either re-tunes the cache.
kernel_tuner(
    kernel_name="batched_cmi_groups",
    variant_fns=(batched_cmi_groups_cpu,),  # CPU body
    extra_fns=(batched_cmi_groups_gpu, _grouped_cmi_njit, _seg_count_kernel),  # device path, covered by the code version
    tuner=_run_batched_cmi_groups_sweep,
    axes={"n_rows": list(_SWEEP_N_ROWS), "n_cols": list(_SWEEP_N_COLS)},
    fallback={"backend_choice": "cpu"},
    gpu_capable=True,
    salt=_SALT,
    cli_label="batched_cmi_groups",
)
