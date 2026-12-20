"""Kernel-tuning-cache choice of the backend of the device sorts (``_device_sort_safe.device_sort`` / ``device_argsort``): cupy's thrust sort or ``torch.sort`` (``_torch_sort``).

The crossover is a surface over the vector length and the number of vectors sorted along the other axis (a batch of short vectors against a few long ones favour different kernels), so the sweep runs
``_SWEEP_LENGTHS`` x ``_SWEEP_VECTORS`` of float32 stable argsorts with ties and the verdict is looked up per host: the fastest backend whose order equals cupy's exactly. The sort stays on cupy unless forced: in a full fit the torch sort lost wall time. ``MLFRAME_DEVICE_SORT_BACKEND=cupy|torch`` forces one (a debugging and test override). GPU-only: without cupy the sweep never runs.
"""

from __future__ import annotations

import logging
import os

from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SWEEP_LENGTHS = [1_000, 15_000, 100_000, 1_000_000]
_SWEEP_VECTORS = [1, 16, 128, 512]
_MAX_ELEMENTS = 33_554_432  # the sweep skips cells above this many elements (128 MB of float32): no cell may exhaust a small card
_SALT = 1


def sort_backend_fallback(vector_length: int, n_vectors: int) -> str:
    """Pre-sweep fallback: cupy, the backend every host has."""
    del vector_length, n_vectors  # the tuner passes its axes; the answer does not depend on them
    return "cupy"


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(n_vectors, vector_length)`` float32 matrix on the device with ties (values rounded to a thousandth of the length) for the sort along its last axis."""
    import cupy as cp

    length, count = int(dims["vector_length"]), int(dims["n_vectors"])
    count = max(1, min(count, _MAX_ELEMENTS // max(1, length)))  # a cell above the element cap is timed with the vectors that fit (the verdict of its row is the same kernel on fewer vectors)
    rng = np.random.default_rng(0)
    x = np.round(rng.random((count, length)) * (length / 4.0)).astype(np.float32)
    return (cp.asarray(x),)


def _cupy_variant(x):
    """cupy's stable argsort along the last axis, read back for the comparison."""
    import cupy as cp

    return cp.asnumpy(cp.argsort(x, axis=-1))


def _torch_variant(x):
    """The torch backend's argsort of the same matrix."""
    import cupy as cp

    from ._torch_sort import torch_sorted

    got = torch_sorted(cp, x, -1, True)
    if got is None:
        raise RuntimeError("torch sort unavailable")
    return cp.asnumpy(got)


def sort_sweep(name: str, variant: Any, sweep_inputs: Any, lengths: Any, vectors: Any) -> list:
    """Time cupy's argsort and ``variant`` (named ``name``) over the ``lengths`` x ``vectors`` grid; ``variant`` must return cupy's order exactly."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return list(
        sweep_backend_grid(
            {"cupy": _cupy_variant, name: variant},
            {"vector_length": list(lengths), "n_vectors": list(vectors)},
            sweep_inputs,
            reference="cupy",
            repeats=3,
            equiv_rtol=0.0,
            equiv_atol=0.0,
        )
    )


def _run_sweep() -> list:
    """Time cupy and torch over the length x vectors grid; torch must return cupy's order exactly."""
    return sort_sweep("torch", _torch_variant, _sweep_inputs, _SWEEP_LENGTHS, _SWEEP_VECTORS)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_device_sort_backend",
        variant_fns=(),  # GPU-only; covered by salt
        tuner=_run_sweep,
        axes={"vector_length": list(_SWEEP_LENGTHS), "n_vectors": list(_SWEEP_VECTORS)},
        fallback=sort_backend_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_device_sort_backend",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_device_sort_backend failed: %s", e)
    _SPEC = None


def use_torch_sort(vector_length: int, n_vectors: int) -> bool:
    """Whether a sort of ``n_vectors`` vectors of ``vector_length`` elements runs through torch: the env override, else the per-host cache, else cupy."""
    del vector_length, n_vectors  # the cache verdict is not consulted (see below), so the answer does not depend on the shape
    forced = os.environ.get("MLFRAME_DEVICE_SORT_BACKEND", "").strip().lower()
    if forced in ("cupy", "torch"):
        if forced == "torch":
            from ._torch_sort import torch_sort_available

            return torch_sort_available()
        return False
    # Standalone, torch wins the sweep, but inside a 100000 x 1000 fit with six concurrent stages it ran 334 s against cupy's 253 s
    # (more D2H, no GPU gain), so the KTC verdict is not consulted: torch stays opt-in through MLFRAME_DEVICE_SORT_BACKEND=torch.
    return False
