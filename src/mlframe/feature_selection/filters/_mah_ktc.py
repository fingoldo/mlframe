"""Kernel-tuning entries of the plug-in MI of joint count tables: one table (key: its row count, host ``_mah._mi_from_joint``) and a batch of equal-shape tables with their own sample
counts (key: the table count, a parallel njit loop over tables). Each is swept against its device twin in every placement."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._ktc_entry import column_entry
from ._mah_twin_gpu import mi_from_joint_batch_dev as _batch_dev_fn
from ._mah_twin_gpu import mi_from_joint_dev as _one_dev_fn

_ONE_SWEEP_ROWS = [64, 512, 4096]
_BATCH_SWEEP_ROWS = [64, 1024, 16384]
_SWEEP_COLS = 16


def _one_host(joint):
    """The host plug-in MI (nats) of one joint count table."""
    from ._mah import _mi_from_joint

    return float(_mi_from_joint(np.ascontiguousarray(joint)))


def _one_dev(joint):
    """The device plug-in MI (nats) of one joint count table (None without a device)."""
    return _one_dev_fn(joint)


def _one_sweep_inputs(dims: dict) -> tuple:
    """A ``(rows, 16)`` table of Poisson counts (fixed seed)."""
    rng = np.random.default_rng(0)
    return (rng.poisson(5.0, size=(int(dims["n_samples"]), _SWEEP_COLS)).astype(np.int64),)


_ONE_SPEC, _one_auto = column_entry(__name__, "mi_from_joint_backend", _one_host, _one_dev, _one_sweep_inputs, _ONE_SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def mi_from_joint_auto(joint: np.ndarray) -> float:
    """The plug-in MI (nats) of a joint count table on the side the cache picks for its row count."""
    j = np.asarray(joint)
    if j.ndim != 2 or not j.size:
        from ._mah import _mi_from_joint

        return float(_mi_from_joint(np.ascontiguousarray(j, dtype=np.float64))) if j.ndim == 2 else 0.0  # Intentional float64: joint-count accumulator
    return float(_one_auto(j))


@njit(cache=True, nogil=True, parallel=True)
def _mi_batch_njit(joints, ns):
    """Plug-in MI (nats) of every ``(Kx, Ky)`` table of ``joints`` with its own sample count, parallel over tables."""
    T, Kx, Ky = joints.shape
    out = np.zeros(T)
    for t in prange(T):
        n = float(ns[t])
        px = np.zeros(Kx)
        py = np.zeros(Ky)
        for a in range(Kx):
            for b in range(Ky):
                px[a] += joints[t, a, b]
                py[b] += joints[t, a, b]
        mi = 0.0
        for a in range(Kx):
            if px[a] == 0:
                continue
            for b in range(Ky):
                nab = joints[t, a, b]
                if nab > 0 and py[b] > 0:
                    mi += (nab / n) * np.log((nab * n) / (px[a] * py[b]))
        out[t] = mi
    return out


def _batch_host(joints, ns):
    """The host plug-in MI of every table of the ``(T, Kx, Ky)`` stack by the parallel njit loop."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        return _mi_batch_njit(np.ascontiguousarray(joints, dtype=np.int64), np.ascontiguousarray(ns, dtype=np.int64))


def _batch_dev(joints, ns):
    """The device plug-in MI of every table of the stack (None without a device)."""
    return _batch_dev_fn(joints, ns)


def _batch_sweep_inputs(dims: dict) -> tuple:
    """``T`` tables of Poisson counts with their sums as sample counts (fixed seed)."""
    rng = np.random.default_rng(0)
    joints = rng.poisson(3.0, size=(int(dims["n_samples"]), 12, 12)).astype(np.int64)
    return joints, joints.sum(axis=(1, 2))


_BATCH_SPEC, _batch_auto = column_entry(__name__, "mi_from_joint_batch_backend", _batch_host, _batch_dev, _batch_sweep_inputs, _BATCH_SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def mi_from_joint_batch_auto(joints: np.ndarray, ns: np.ndarray) -> np.ndarray:
    """``(T,)`` plug-in MI values of the ``(T, Kx, Ky)`` count tables on the side the cache picks for ``T``."""
    j = np.asarray(joints)
    if j.ndim != 3 or not j.size:
        return np.zeros(int(j.shape[0]) if j.ndim == 3 else 0)
    return np.asarray(_batch_auto(j, np.asarray(ns)), dtype=np.float64)  # Intentional float64: statistic output


__all__ = ["_ONE_SPEC", "_BATCH_SPEC", "_ONE_SWEEP_ROWS", "_BATCH_SWEEP_ROWS", "mi_from_joint_auto", "mi_from_joint_batch_auto"]
