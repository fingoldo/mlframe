"""Kernel-tuning-cache choice between cupy's 2-D argsort and the packed-key sort (``_device_sort_safe.packed_f32_argsort``) of a float32 matrix sorted along its last axis.

The packed sort puts every vector's ``column | value bits | row`` in one 64-bit key and sorts the whole matrix once; it beat the library's 2-D sort from a handful of vectors at every length measured on the
development card (64 x 50000: 7 ms against 31, 1000 x 4000: 9 ms against 37) and tied it for two or three short ones. The sweep times both over ``_SWEEP_LENGTHS`` x ``_SWEEP_VECTORS`` and the verdict is looked
up per host; the fixed rule that served before the first sweep is the fallback. ``MLFRAME_PACKED_SORT_ROUTE=0`` keeps the library sort, ``=1`` forces the packed one (a debugging and test override). GPU-only.
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

_SWEEP_LENGTHS = [1_000, 15_000, 50_000, 100_000, 200_000]
_SWEEP_VECTORS = [1, 2, 4, 16, 128, 512]
_MAX_ELEMENTS = 33_554_432  # the sweep skips cells above this many elements (128 MB of float32): no cell may exhaust a small card
_LONG_VECTOR = 80_000  # fallback rule: from this length two vectors are enough, below it four
_SALT = 1


def packed_sort_fallback(vector_length: int, n_vectors: int) -> str:
    """Pre-sweep rule: the packed sort for four or more vectors (two from ``_LONG_VECTOR`` elements), else the library sort."""
    return "packed" if int(n_vectors) >= (2 if int(vector_length) >= _LONG_VECTOR else 4) else "cupy"


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(n_vectors, vector_length)`` float32 matrix on the device with ties (values rounded to a quarter of the length)."""
    import cupy as cp

    length, count = int(dims["vector_length"]), int(dims["n_vectors"])
    count = max(1, min(count, _MAX_ELEMENTS // max(1, length)))
    rng = np.random.default_rng(0)
    return (cp.asarray(np.round(rng.random((count, length)) * (length / 4.0)).astype(np.float32)),)


def _cupy_variant(x):
    """cupy's argsort along the last axis, read back for the comparison."""
    import cupy as cp

    return cp.asnumpy(cp.argsort(x, axis=-1))


def _packed_variant(x):
    """The packed-key argsort of the same matrix."""
    import cupy as cp

    from ._device_sort_safe import packed_f32_argsort

    got = packed_f32_argsort(cp, x)
    if got is None:
        raise RuntimeError("packed sort unavailable for this shape")
    return cp.asnumpy(got)


def _run_sweep() -> list:
    """Time cupy and the packed sort over the length x vectors grid; the packed order must equal cupy's exactly."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return list(
        sweep_backend_grid(
            {"cupy": _cupy_variant, "packed": _packed_variant},
            {"vector_length": list(_SWEEP_LENGTHS), "n_vectors": list(_SWEEP_VECTORS)},
            _sweep_inputs,
            reference="cupy",
            repeats=3,
            equiv_rtol=0.0,
            equiv_atol=0.0,
        )
    )


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_packed_sort_backend",
        variant_fns=(),  # GPU-only; covered by salt
        tuner=_run_sweep,
        axes={"vector_length": list(_SWEEP_LENGTHS), "n_vectors": list(_SWEEP_VECTORS)},
        fallback=packed_sort_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_packed_sort_backend",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_packed_sort_backend failed: %s", e)
    _SPEC = None


def use_packed_sort(vector_length: int, n_vectors: int) -> bool:
    """Whether a float32 sort of ``n_vectors`` vectors of ``vector_length`` elements along the last axis runs through the packed-key sort: the env override, else the per-host cache, else the fixed rule."""
    forced = os.environ.get("MLFRAME_PACKED_SORT_ROUTE", "").strip()
    if forced == "0":
        return False
    if forced == "1":
        return True
    if _SPEC is not None:
        try:
            return str(_SPEC.choose(vector_length=int(vector_length), n_vectors=int(n_vectors))) == "packed"
        except Exception as exc:  # the cache is optional; the fixed rule answers
            logger.debug("fe_packed_sort_backend choose failed (%s: %s); the fixed rule answers", type(exc).__name__, exc)
    return packed_sort_fallback(vector_length, n_vectors) == "packed"
