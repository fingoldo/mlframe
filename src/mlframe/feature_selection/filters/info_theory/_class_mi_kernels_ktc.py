"""Kernel-tuning entry of the plug-in MI from class arrays (``compute_mi_from_classes``): host numpy path against the device twin, swept in
every placement of the data by ``host_device_sweep``. ``compute_mi_from_classes_auto`` is the call site: it asks the cache per row count."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .._ktc_fallback import host_device_sweep, rows_fallback
from ._class_mi_kernels import compute_mi_from_classes as _host_mi
from ._class_mi_kernels_twin_gpu import compute_mi_from_classes_dev as _dev_mi

logger = logging.getLogger(__name__)

#: row counts the sweep times
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
#: pre-sweep floor of the row-count fallback: the device cannot win below this size on the measured host
DEVICE_FALLBACK_ROWS = 1_000_000
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """Two class arrays of ``n_samples`` rows (8 x 2 classes, fixed seed) with their count marginals, the same data for every placement."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    cx = rng.integers(0, 8, n).astype(np.int32)
    cy = ((cx + rng.integers(0, 2, n)) % 2).astype(np.int32)
    fx = np.bincount(cx, minlength=8).astype(np.int32)
    fy = np.bincount(cy, minlength=2).astype(np.int32)
    return cx, fx, cy, fy


def _sweep_host(cx: np.ndarray, fx: np.ndarray, cy: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """The host plug-in MI, as a one-element vector."""
    return np.asarray([_host_mi(np.asarray(cx), np.asarray(fx), np.asarray(cy), np.asarray(fy))], dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


def _sweep_device(cx: Any, fx: Any, cy: Any, fy: Any) -> np.ndarray:
    """The device plug-in MI of the arrays as placed, as a one-element vector; the host arrays are used when the device path cannot take them."""
    out = _dev_mi(cx, fx, cy, fy)
    if out is None:
        raise RuntimeError("no usable device for the class MI")
    return np.asarray([float(out)], dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="class_mi_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-12, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="class_mi_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("class_mi_backend kernel_tuner registration failed: %s", e)
    _SPEC = None


def compute_mi_from_classes_auto(classes_x: Any, freqs_x: Any, classes_y: Any, freqs_y: Any, dtype: type = np.int32) -> float:
    """Plug-in MI of two class arrays on the side the kernel tuning cache picks for their row count (device where it wins and cupy answers, else host)."""
    n = int(np.asarray(classes_x).size) if not hasattr(classes_x, "__cuda_array_interface__") else int(classes_x.size)
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=n)) == "device":
                dev = _dev_mi(classes_x, freqs_x, classes_y, freqs_y, dtype)
                if dev is not None:
                    return float(dev)
        except Exception as exc:  # the cache is optional: the host answer stands
            logger.debug("class MI KTC choose failed (%s); host path", exc)
    return _host_mi(np.asarray(classes_x), np.asarray(freqs_x), np.asarray(classes_y), np.asarray(freqs_y), dtype)  # type: ignore[no-any-return]


__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "compute_mi_from_classes_auto"]


from .._ktc_entry import column_entry as _column_entry
from ._class_mi_kernels import weighted_class_freqs as _host_wcf
from ._class_mi_kernels_twin_gpu import weighted_class_freqs_dev as _dev_wcf

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_WCF_ROWS = [100_000, 1_000_000, 8_000_000]
_WCF_CLASSES = 32


def _wcf_inputs(dims: dict) -> tuple:
    """Class codes in ``[0, 32)`` and positive row weights (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.integers(0, _WCF_CLASSES, n).astype(np.int32), rng.random(n)


def _wcf_host(classes, weights, n_classes=_WCF_CLASSES):
    """The host weighted frequencies."""
    return _host_wcf(classes, weights, n_classes)


def _wcf_dev(classes, weights, n_classes=_WCF_CLASSES):
    """The device weighted frequencies (None without a device)."""
    return _dev_wcf(classes, weights, n_classes)


_WCF_SPEC, _wcf_auto = _column_entry(__name__, "weighted_class_freqs_backend", _wcf_host, _wcf_dev, _wcf_inputs, _WCF_ROWS, rtol=1e-9, atol=1e-12)


def weighted_class_freqs_auto(classes: Any, weights: Any, n_classes: int) -> np.ndarray:
    """``weighted_class_freqs`` on the side the cache picks for the row count."""
    return _wcf_auto(classes, weights, int(n_classes))  # type: ignore[no-any-return]


from ._class_mi_kernels import compute_relevance_score as _host_rel
from ._class_mi_kernels_twin_gpu import compute_relevance_score_dev as _dev_rel

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_REL_ROWS = [10_000, 100_000, 1_000_000]


def _rel_inputs(dims: dict) -> tuple:
    """Two class arrays with their count marginals and the SU switch off (fixed seed)."""
    cx, fx, cy, fy = _sweep_inputs(dims)
    return cx, fx, cy, fy, 0


def _rel_host(classes_x, freqs_x, classes_y, freqs_y, use_su=0):
    """The host plug-in MI or SU as a one-element vector."""
    return np.asarray([_host_rel(bool(use_su), np.asarray(classes_x), np.asarray(freqs_x), np.asarray(classes_y), np.asarray(freqs_y))])


def _rel_dev(classes_x, freqs_x, classes_y, freqs_y, use_su=0):
    """The device plug-in MI or SU as a one-element vector (None without a device)."""
    out = _dev_rel(bool(use_su), classes_x, freqs_x, classes_y, freqs_y)
    return None if out is None else np.asarray([out])


_REL_SPEC, _rel_auto = _column_entry(__name__, "relevance_score_backend", _rel_host, _rel_dev, _rel_inputs, _REL_ROWS, rtol=1e-9, atol=1e-12)


def compute_relevance_score_auto(use_su: bool, classes_x: Any, freqs_x: Any, classes_y: Any, freqs_y: Any, dtype: type = np.int32, use_mm: bool = False, use_cs: bool = False) -> float:
    """``compute_relevance_score`` on the side the cache picks for the row count; the Miller-Madow and Chao-Shen branches stay on the host."""
    if use_mm or use_cs or len(classes_x) == 0:
        return float(_host_rel(use_su, classes_x, freqs_x, classes_y, freqs_y, dtype, use_mm, use_cs))
    return float(_rel_auto(classes_x, freqs_x, classes_y, freqs_y, int(bool(use_su)))[0])
