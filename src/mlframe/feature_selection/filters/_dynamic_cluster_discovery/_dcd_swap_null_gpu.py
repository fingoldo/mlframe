"""Device twin of the grouped member null of the DCD swap (``_dcd_swap_null._member_null_cmi_prange_grouped``): the number of the ``B`` shuffled draws whose conditional MI meets the observed one.

A draw is a shuffle of the member column ``x``; its two joints are the occupied cells of ``(Z class, x)`` and ``(Y,Z class, x)``. On the device each draw is one COLUMN of a ``(rows, draws)`` key matrix
``class * nb_x + x`` and the plug-in entropy of every column comes from ``_fe_cmi_perm_null_gpu._sparse_batched_entropy_k`` (one batched sort along the rows and a run length per column: the occupied cells
are the runs of equal keys), so no histogram of ``classes * nb_x`` cells ever exists, on the host or the device. The draws themselves are made on the host from the caller's generator (the draws, hence the
p-value, are those of the serial path) and go over in blocks sized from the room under the calling thread's pool (a block that runs out of memory is halved). Host or device is chosen per call from the
kernel-tuning entry ``dcd_member_null_backend`` (work = rows x draws), else from the ``DEVICE_FALLBACK_ROWS`` floor.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback
from .._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["exceed_count_gpu", "member_null_device_chosen"]

#: rows x draws from which the device takes the null before a sweep has run (a 500000-row fit with 199 draws is 1e8; the host grouped kernel needs 4.7 s there).
DEVICE_FALLBACK_ROWS = 20_000_000
_SWEEP_N = 20_000
_SWEEP_ROWS = [_SWEEP_N * k for k in (10, 40, 160, 640)]
_SALT = 1
#: device bytes of one element of one draw while its joint is sorted and run-length counted (int64 keys and their sorted copy, the run flags, positions and weights).
_BYTES_PER_ELEMENT = 56


def _device(cp: Any, a: Any, dtype: Any = None) -> Any:
    """``a`` on the device (a device array is used as it is, a host array is uploaded), in ``dtype`` when given."""
    d = a if isinstance(a, cp.ndarray) else cp.asarray(a)
    return d if dtype is None or d.dtype == dtype else d.astype(dtype)


def _rows_entropy(cp: Any, keys: Any, clogc: Any, ln_n: float, inv_n: float) -> Any:
    """Plug-in entropy of every ROW of the ``(draws, n)`` int64 ``keys`` (a key is one occupied cell): the rows are sorted, the cells are the runs of equal keys, and ``H = ln n - sum(c ln c) / n``. No
    ``maximum.accumulate`` (not implemented by every cupy), only a flag per element, ``flatnonzero``, ``diff`` and a weighted ``bincount``."""
    from .._device_sort_safe import device_sort

    r, n = int(keys.shape[0]), int(keys.shape[1])
    flat = device_sort(keys, axis=1).reshape(-1)
    starts = cp.empty(flat.shape[0], dtype=cp.bool_)
    starts[0] = True
    starts[1:] = flat[1:] != flat[:-1]
    starts[::n] = True  # a run never crosses a row
    pos = cp.flatnonzero(starts)
    runs = cp.diff(pos, append=cp.asarray([flat.shape[0]], dtype=pos.dtype))
    sums = cp.bincount(pos // n, weights=clogc[runs], minlength=r)
    return ln_n - sums * inv_n


@oom_resilient
def exceed_count_gpu(
    shuffles: Any,
    nb_x: int,
    z_classes: Any,
    yz_classes: Any,
    entropy_z: float,
    entropy_yz: float,
    member_rel: float,
    *,
    out_device: bool = False,
) -> Any:
    """Number of draws (rows of ``shuffles``, member-column codes) with ``H(X,Z) + H(Y,Z) - H(Z) - H(X,Y,Z) >= member_rel``, or ``None`` when the device cannot run it (no cupy, a failure): the caller then
    runs the host kernel. The arrays may be host or device arrays (device ones are not uploaded again); ``out_device=True`` returns the count as a 1-element device array and never synchronises on it.
    """
    try:
        import cupy as cp

        from .._device_blocks import run_column_blocks
        from .._device_sort_safe import device_room

        n_draws, n = int(shuffles.shape[0]), int(shuffles.shape[1])
        if n_draws == 0 or n == 0:
            return cp.zeros(1, dtype=cp.int64) if out_device else 0
        inv_n = 1.0 / float(n)
        ks = cp.arange(n + 1, dtype=cp.float64)  # Intentional float64: exact c * ln c of the integer run lengths
        clogc = ks * cp.log(cp.maximum(ks, 1.0))
        ln_n = float(np.log(float(n)))
        zc = _device(cp, z_classes, cp.int64) * np.int64(nb_x)
        yzc = _device(cp, yz_classes, cp.int64) * np.int64(nb_x)
        block = int(max(1, min(n_draws, (device_room(cp) // 4) // (n * _BYTES_PER_ELEMENT))))
        total = cp.zeros(1, dtype=cp.int64)

        def work(lo: int, hi: int) -> int:
            """Count the draws ``lo:hi`` that meet ``member_rel`` (their codes as one ``(hi - lo, n)`` block, widened on the device)."""
            blk = shuffles[lo:hi] if isinstance(shuffles, cp.ndarray) else np.ascontiguousarray(shuffles[lo:hi])
            x = _device(cp, blk).astype(cp.int64)
            h_xz = _rows_entropy(cp, zc[None, :] + x, clogc, ln_n, inv_n)
            h_xyz = _rows_entropy(cp, yzc[None, :] + x, clogc, ln_n, inv_n)
            val = h_xz + float(entropy_yz) - float(entropy_z) - h_xyz
            total[0] += cp.count_nonzero(cp.maximum(val, 0.0) >= float(member_rel))
            return hi - lo

        run_column_blocks(cp, n_draws, block, work)
        return total if out_device else int(total[0])
    except Exception as exc:  # a device failure must not lose the swap decision: the host kernel counts instead
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "dcd_member_null.device_failed", logging.WARNING, "DCD member null: the device path failed (%s: %s); the host kernel counts the draws", type(exc).__name__, exc)
        return None


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _sweep_inputs(dims: dict) -> tuple:
    """``(shuffles, nb_x, z_classes, yz_classes, entropy_z, entropy_yz, member_rel, z_nclasses, yz_nclasses)``: 20000 rows of a 12-level member over a near-distinct 5-column conditioning set,
    ``dims["n_samples"] / 20000`` shuffled draws and a threshold next to the first draw's value (a count that is neither 0 nor all of them)."""
    from ..info_theory import entropy, merge_vars
    from .._numba_utils import unpack_and_sort
    from ._dcd_swap_null import conditional_mi_col

    rng = np.random.default_rng(0)
    nb = 12
    data = rng.integers(0, nb, (_SWEEP_N, 8)).astype(np.int32)
    nbins = np.full(8, nb, dtype=np.int64)
    z = np.arange(1, 6, dtype=np.int64)
    zc, fz, znc = merge_vars(data, z, None, nbins)
    yzc, fyz, yznc = merge_vars(data, unpack_and_sort(np.array([6], dtype=np.int64), z), None, nbins)
    h_z, h_yz = float(entropy(fz)), float(entropy(fyz))
    col = data[:, 0].astype(np.int8)
    draws = np.empty((max(1, int(dims["n_samples"]) // _SWEEP_N), _SWEEP_N), dtype=np.int8)
    for b in range(draws.shape[0]):
        s = col.copy()
        rng.shuffle(s)
        draws[b] = s
    rel = float(conditional_mi_col(draws[0].astype(np.int64), nb, zc.astype(np.int64), int(znc), yzc.astype(np.int64), int(yznc), h_z, h_yz)) + 1e-9
    return (draws, nb, zc, yzc, h_z, h_yz, rel, int(znc), int(yznc))


#: the placements of the data a caller can have, as ``(input, output)``: the fit's draws and class labels are host arrays and it reads a host count; a caller that keeps the codes on the device reads
#: them there, and one that goes on with the count on the device does not read it back. Each is swept, so the choice follows where the data lives (``kernel_tuning_cache.residency_report`` prints them).
_SWEEP_RESIDENCIES = [("host", "host"), ("host", "device"), ("device", "host"), ("device", "device")]


def _sweep_place(inputs: tuple, residency: str) -> tuple:
    """The sweep inputs with the arrays on the device (``residency == "device"``), outside the timing; the host placement is the inputs as made."""
    if residency != "device":
        return inputs
    import cupy as cp

    draws, nb, zc, yzc, h_z, h_yz, rel, znc, yznc = inputs
    return (cp.asarray(draws), nb, cp.asarray(zc), cp.asarray(yzc), h_z, h_yz, rel, znc, yznc)


def _host_value(count: Any, data_out_residency: str) -> Any:
    """The count in the placement the scenario asks for, as a comparable value (a 1-element vector)."""
    if data_out_residency == "device":
        import cupy as cp

        return cp.asarray(np.asarray([int(count)], dtype=np.int64))
    return np.asarray([int(count)], dtype=np.int64)


def _sweep_host(draws: Any, nb: int, zc: Any, yzc: Any, h_z: float, h_yz: float, rel: float, znc: int, yznc: int, data_out_residency: str = "host") -> Any:
    """The host grouped kernel (device-resident inputs are read back first: that is what a host kernel costs on data that lives on the device)."""
    from ._dcd_swap_null import _group_layout, _member_null_cmi_prange_grouped

    if not isinstance(draws, np.ndarray):
        import cupy as cp

        draws, zc, yzc = cp.asnumpy(draws), cp.asnumpy(zc), cp.asnumpy(yzc)
    order_z, start_z = _group_layout(zc.astype(np.int64), znc)
    order_yz, start_yz = _group_layout(yzc.astype(np.int64), yznc)
    ks = np.arange(draws.shape[1] + 1, dtype=np.float64)  # Intentional float64: exact c * ln c of the integer counts
    clogc = ks * np.log(np.maximum(ks, 1.0))
    return _host_value(_member_null_cmi_prange_grouped(draws, nb, order_z, start_z, order_yz, start_yz, clogc, h_z, h_yz, rel), data_out_residency)


def _sweep_device(draws: Any, nb: int, zc: Any, yzc: Any, h_z: float, h_yz: float, rel: float, znc: int, yznc: int, data_out_residency: str = "host") -> Any:
    """The device twin; a failure raises, so it is never recorded as a host time."""
    out_device = data_out_residency == "device"
    out = exceed_count_gpu(draws, nb, zc, yzc, h_z, h_yz, rel, out_device=out_device)
    if out is None:
        raise RuntimeError("dcd_member_null_backend: the device path declined the sweep input")
    return out if out_device else np.asarray([out], dtype=np.int64)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="dcd_member_null_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-9, atol=0.0, residency=True),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        residencies=tuple(_SWEEP_RESIDENCIES),
        salt=_SALT,
        cli_label="dcd_member_null_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for dcd_member_null_backend failed: %s", e)
    _SPEC = None

member_null_device_chosen = ktc_device_chooser(__name__, "dcd_member_null_backend", env="MLFRAME_DCD_NULL_DEVICE", pairs=True)
