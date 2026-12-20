"""Kernel-tuning-cache dispatch of the permutation draw of the binned-aggregate null: ``Generator.permutation`` on the host or ``RandomState.permutation`` on the device.

A permutation of ``n`` rows costs about 0.6 s per 10 million rows on the host (one thread, the device idle) and about 0.12 s on the device (measured when the switch was introduced); below some row count the launch and the
seeding of a device generator cost more than the host draw. The sweep times one permutation over a grid of row counts; both variants return the same checksum (a permutation holds each row index once), because the
two generators draw different permutations by design (the null maxima differ by permutation noise, the selection does not). ``MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS`` (an integer row count; ``0`` always, a huge value
never) keeps its old meaning and, when set, wins over the cache.

GPU-only: without cupy the sweep never runs and ``use_device_perms`` returns False.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from ._ktc_fallback import device_from_rows, host_device_sweep

logger = logging.getLogger(__name__)

#: Pre-sweep fallback: the row count from which the device draws the permutations (the value the switch shipped with).
BINAGG_PERMS_DEVICE_FALLBACK_ROWS = 2_000_000
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [50_000, 200_000, 1_000_000, 4_000_000]
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """``(n,)``: the row count to permute."""
    return (int(dims["n_samples"]),)


def _checksum(perm: np.ndarray) -> np.ndarray:
    """A permutation of ``n`` rows holds each index once: its size, sum and largest index are fixed numbers, so two valid draws give the same vector."""
    p = np.asarray(perm, dtype=np.int64)
    return np.array([float(p.size), float(p.sum()), float(p.max())])  # Intentional float64: comparison vector


def _host_variant(n: int):
    """One host permutation of ``n`` rows."""
    return _checksum(np.random.default_rng(0).permutation(n))


def _device_variant(n: int):
    """One device permutation of ``n`` rows, read back."""
    import cupy as cp

    return _checksum(cp.asnumpy(cp.random.RandomState(0).permutation(n)))


_run_sweep = host_device_sweep(__name__, _host_variant, _device_variant, rtol=0.0, atol=0.0, residency=False)


def binagg_perms_fallback(n_samples: int) -> str:
    """Pre-sweep fallback: the device from the row count the switch shipped with."""
    return device_from_rows(int(n_samples), BINAGG_PERMS_DEVICE_FALLBACK_ROWS)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_binagg_perms_device",
        variant_fns=(),  # GPU-only cupy path; covered by salt
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=binagg_perms_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_binagg_perms_device",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_binagg_perms_device failed: %s", e)
    _SPEC = None


def use_device_perms(n_rows: int) -> bool:
    """Whether the null permutations of ``n_rows`` rows are drawn on the device: the integer override, else the per-host cache, else the measured fallback."""
    raw = os.environ.get("MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS", "").strip()
    if raw:
        try:
            return int(n_rows) >= int(raw)
        except ValueError:
            logger.warning("MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS=%r is not an integer; the kernel-tuning cache decides", raw)
    n = min(int(n_rows), max(_SWEEP_ROWS))  # past the swept grid the verdict of its last cell holds
    if _SPEC is None:
        return binagg_perms_fallback(n) == "device"
    try:
        return str(_SPEC.choose(n_samples=n)) == "device"
    except Exception as exc:
        logger.debug("fe_binagg_perms_device: KTC choose() failed, using the fallback: %s", exc)
        return binagg_perms_fallback(n) == "device"
