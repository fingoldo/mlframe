"""Device twin of ``conditional_quantile_rank_fe`` for the fit-on-the-rows-ranked case (``x_i_fit`` and ``x_j_bins_fit`` not given).

The host loops over the bins, sorts each bin's finite values and takes ``searchsorted(side="right")`` of the bin's rows against them. On the device the same
numbers come from one ``lexsort`` over (bin, value): the right-hand rank of a row is the end of its tie run minus the start of its bin, divided by the bin's
finite count. Rows with a non-finite value sit in a sentinel bin and come back NaN, as on the host.

A device fault returns ``None`` and the caller takes the host path.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

#: Rows from which the device twin is the default choice before the first sweep (below it the host loop over a few bins is faster than the launches); the per-host sweep of ``cqr_backend`` replaces it.
DEVICE_MIN_ROWS = 50_000
DEVICE_FALLBACK_ROWS = DEVICE_MIN_ROWS
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 20_000, 50_000, 100_000, 300_000]
_SWEEP_BINS = 10
_SALT = 1


def use_device_cqr(n_rows: int) -> bool:
    """Whether the rank runs on the device: ``MLFRAME_CQR_DEVICE=0|1`` forces a path, else from ``DEVICE_MIN_ROWS`` rows when a device is usable."""
    forced = os.environ.get("MLFRAME_CQR_DEVICE", "").strip()
    if forced == "0":
        return False
    from mlframe.feature_selection.filters._gpu_policy import cuda_available_for_run, gpu_globally_disabled

    if gpu_globally_disabled() or not cuda_available_for_run():
        return False
    if forced == "1":
        return True
    if _SPEC is not None:
        try:
            return str(_SPEC.choose(n_samples=int(n_rows))) == "device"
        except Exception as exc:  # the cache is optional; the fixed row bound answers
            logger.debug("cqr_backend choose failed (%s: %s); the row bound answers", type(exc).__name__, exc)
    return int(n_rows) >= DEVICE_MIN_ROWS


@oom_resilient
def _rank_device(x_i: np.ndarray, x_j_bins: np.ndarray, with_sorted_bins: bool, out_dtype: Any = np.float64) -> "tuple[np.ndarray, list[np.ndarray]] | None":  # Intentional float64: the default is the double rank of the host twin
    """The within-bin percentile rank of ``x_i`` per ``x_j_bins`` value, double in ``[0, 1]`` (NaN for a non-finite row); ``None`` on a device fault.

    The result is ``(ranks, sorted_bins)``: ``sorted_bins[c]`` holds the sorted finite values of bin id ``c`` for ``c`` in ``0 .. x_j_bins.max()``, the reference a
    recipe stores (empty for a bin without finite values; the list is empty unless ``with_sorted_bins``). ``out_dtype`` narrower than double casts the ranks on the device before they are copied back.
    """
    try:
        import cupy as cp

        from mlframe.feature_selection.filters._device_sort_safe import sort_room

        xv = cp.asarray(x_i)
        n = int(xv.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.float64), []  # Intentional float64: the rank is a ratio of integer counts, exact in double, and the CPU twin returns float64
        finite = cp.isfinite(xv)
        codes = cp.asarray(x_j_bins).astype(cp.int64)
        cmin = codes.min()
        b = cp.where(finite, codes - cmin + 1, 0)
        v = cp.where(finite, xv, 0)
        with sort_room(v):
            order = cp.lexsort(cp.stack([v, b]))
        sv = v[order]
        sb = b[order]
        new_run = cp.empty(n, dtype=cp.bool_)
        new_run[0] = True
        new_run[1:] = (sb[1:] != sb[:-1]) | (sv[1:] != sv[:-1])
        run_id = cp.cumsum(new_run) - 1
        run_ends = cp.concatenate([cp.flatnonzero(new_run)[1:], cp.asarray([n])])
        end_of_pos = run_ends[run_id]
        counts = cp.bincount(b)
        starts = cp.cumsum(counts) - counts
        rank_sorted = (end_of_pos - starts[sb]).astype(cp.float64) / counts[sb].astype(cp.float64)  # Intentional float64: the rank is a ratio of integer counts, exact in double, and the CPU twin returns float64
        out = cp.empty(n, dtype=cp.float64)
        out[order] = rank_sorted
        out = cp.where(finite, cp.clip(out, 0.0, 1.0), cp.nan)
        ranks = cp.asnumpy(out if np.dtype(out_dtype) == np.float64 else out.astype(out_dtype))  # Intentional float64: a double result is copied as it is
        if not with_sorted_bins:
            return ranks, []
        # the bin counts come back in one read, the sorted values in another, and the code range is taken from the host input (``int(counts[0])``, ``int(cmin)`` and ``int(codes.max())`` were three more
        # blocking scalar reads of values the host already holds)
        counts_h = cp.asnumpy(counts)
        host_sorted = cp.asnumpy(sv)[int(counts_h[0]) :]
        per_bin = np.split(host_sorted, np.cumsum(counts_h[1:])[:-1]) if counts_h.size > 1 else []
        codes_h = np.asarray(x_j_bins).astype(np.int64)
        first = int(codes_h.min())
        top = int(codes_h.max())
        sorted_bins = [per_bin[c - first] if 0 <= c - first < len(per_bin) else host_sorted[:0] for c in range(top + 1)]
        return ranks, sorted_bins
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("device conditional quantile rank failed (%s: %s); host path", type(exc).__name__, exc)
        return None


def _sweep_inputs(dims: dict) -> tuple:
    """``(x_i, x_j_bins)``: a normal column with non-finite holes and ``_SWEEP_BINS`` conditioning bins (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    x = rng.standard_normal(n)
    x[rng.integers(0, n, max(1, n // 100))] = np.nan
    return x, rng.integers(0, _SWEEP_BINS, n).astype(np.int64)


def _sweep_host(x_i: np.ndarray, x_j_bins: np.ndarray) -> np.ndarray:
    """The host loop on the sweep inputs."""
    from ._conditional_quantile_rank_fe import conditional_quantile_rank_host

    x_i, x_j_bins = np.asarray(x_i), np.asarray(x_j_bins)
    return conditional_quantile_rank_host(x_i, x_j_bins, x_i, x_j_bins)


def _sweep_device(x_i: Any, x_j_bins: Any) -> np.ndarray:
    """The device rank on the sweep inputs, host in and host out."""
    got = conditional_quantile_rank_device(x_i, x_j_bins)
    if got is None:
        raise RuntimeError("device conditional quantile rank declined")
    return got


try:
    from ._ktc_fallback import host_device_sweep, rows_fallback

    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="cqr_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-12, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="cqr_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the row bound decides
    logger.warning("kernel_tuner spec build for cqr_backend failed: %s", e)
    _SPEC = None


def conditional_quantile_rank_device(x_i: np.ndarray, x_j_bins: np.ndarray) -> "np.ndarray | None":
    """The within-bin percentile rank of ``x_i`` per ``x_j_bins`` value, double in ``[0, 1]`` (NaN for a non-finite row); ``None`` on a device fault."""
    out = _rank_device(x_i, x_j_bins, False)
    return None if out is None else out[0]


def conditional_quantile_rank_device_with_bins(x_i: np.ndarray, x_j_bins: np.ndarray, out_dtype: Any = np.float64) -> "tuple[np.ndarray, list[np.ndarray]] | None":  # Intentional float64: the default is the double rank
    """:func:`conditional_quantile_rank_device` plus the per-bin sorted finite values a recipe stores, the ranks in ``out_dtype``; ``None`` on a device fault."""
    return _rank_device(x_i, x_j_bins, True, out_dtype)
