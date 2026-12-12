"""kernel_tuning_cache choice of the row-chunk height of the degenerate-column device scan (``_mrmr_degenerate_scan_gpu.col_audit_fused``).

The scanned matrix is the frame store's device block in its only caller (the audit), so the sweep measures device-resident inputs only; the host twin ``audit_stats_host`` (numba, the same
hash) is the reference every height must reproduce exactly (counts, min / max and hash are integers or order-free), timed with its read-back as the placement a host caller would pay. The
keys are the row and column counts: the chunk height decides how many blocks fill the card (a narrow frame of few chunks leaves multiprocessors idle; a short chunk adds partials to fold).
Until a sweep has run on the host the default (8192 rows) stands.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from ._ktc_entry import host_readback_variant

logger = logging.getLogger(__name__)

_SALT = 1
# literal-set-ok: the chunk heights and the dims of this kernel's own sweep, chosen from its measured cost curve
_HEIGHTS = [2048, 4096, 8192, 16384, 32768]
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 100_000, 300_000]  # 300000 x 1000 float32 is 1.2 GB, within the 4 GB card beside the sweep copies
_SWEEP_COLS = [16, 64, 256, 1000]


def _name(rows: int) -> str:
    """The variant name of a chunk height."""
    return f"r{rows}"


def _parse(choice: str) -> Optional[int]:
    """The chunk height of a variant name, None for the host twin or an unknown name."""
    if not choice.startswith("r"):
        return None
    try:
        return int(choice[1:])
    except ValueError as exc:
        logger.debug("unknown degenerate-scan variant %r (%s); host twin used", choice, type(exc).__name__)
        return None


def _stack(res: tuple) -> np.ndarray:
    """The five statistics as one comparable ``(6, m)`` double matrix (the 64-bit hash split into its exact 32-bit halves)."""
    n_nan, n_fin, lo, hi, hsh = (np.asarray(v.get() if hasattr(v, "get") else v) for v in res)
    hsh = hsh.astype(np.uint64)
    return np.vstack([n_nan, n_fin, lo, hi, hsh & np.uint64(0xFFFFFFFF), hsh >> np.uint64(32)]).astype(
        # Intentional float64: the sweep compares the five statistics as one double matrix (exact for the 32-bit hash halves and the counts)
        np.float64
    )  # Intentional float64: comparison matrix of exact integers and float32 values


def _audit_twin():
    """The host twin (imported when the sweep runs)."""
    from ._mrmr_degenerate_scan_gpu import audit_stats_host

    return audit_stats_host


_host_variant = host_readback_variant(_audit_twin, _stack)


def _device_variant(rows: int):
    """The fused scan at one chunk height (a host block is uploaded first)."""

    def run(M: Any) -> np.ndarray:
        """The five statistics of ``M`` at this height, as a host matrix."""
        import cupy as cp

        from ._mrmr_degenerate_scan_gpu import audit_stats

        return _stack(audit_stats(cp, cp.asarray(M), rows_per_chunk=rows))

    run.__name__ = _name(rows)
    return run


def _make_inputs(dims: dict) -> tuple:
    """A float32 block of the swept shape with NaN holes, an infinite value, a constant column and a duplicate (fixed seed)."""
    rng = np.random.default_rng(0)
    n, m = int(dims["n_samples"]), int(dims["n_cols"])
    M = rng.standard_normal((n, m)).astype(np.float32)
    M[:: max(2, n // 97), 0] = np.nan
    M[n // 2, 0] = np.inf
    if m > 2:
        M[:, 1] = 3.5
        M[:, 2] = M[:, 0]
    return (M,)


def _run_sweep():
    """The per-host sweep of every chunk height against the host twin over the row x column grid, device-resident inputs."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants: dict = {"host": _host_variant}
    for rows in _HEIGHTS:
        variants[_name(rows)] = _device_variant(rows)
    return sweep_backend_grid(
        variants,
        {"n_samples": list(_SWEEP_ROWS), "n_cols": list(_SWEEP_COLS)},
        _make_inputs,
        reference="host",
        residencies=("device",),
        repeats=10,
        equiv_rtol=0.0,
        equiv_atol=0.0,
    )


def _fallback(n_samples: int = 0, n_cols: int = 0, **_dims: Any) -> str:
    """Untuned rule: the default chunk height."""
    from ._mrmr_degenerate_scan_gpu import DEFAULT_ROWS_PER_CHUNK

    return _name(DEFAULT_ROWS_PER_CHUNK)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    degenerate_scan_spec: "TunerSpec | None" = kernel_tuner(
        kernel_name="degenerate_scan_geometry",
        variant_fns=(),  # the kernel source is versioned by the salt; every height is measured by the sweep
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS), "n_cols": list(_SWEEP_COLS)},
        fallback=_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="degenerate_scan_geometry",
    )
except Exception as e:
    logger.warning("degenerate_scan_geometry: kernel_tuner registration failed, the default chunk height stands: %s", e)
    degenerate_scan_spec = None


def tuned_rows_per_chunk(n: int, m: int) -> Optional[int]:
    """The chunk height the cache picks for an ``(n, m)`` block, or None (no entry, or the host twin won: a resident caller keeps the device default); ``choose`` memoizes per dims."""
    if degenerate_scan_spec is None:
        return None
    return _parse(str(degenerate_scan_spec.choose(n_samples=int(n), n_cols=int(m))))


__all__ = ["degenerate_scan_spec", "tuned_rows_per_chunk"]
