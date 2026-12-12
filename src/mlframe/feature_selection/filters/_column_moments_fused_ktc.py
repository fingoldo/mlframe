"""kernel_tuning_cache choice of the launch geometry of the fused column moments (``_column_moments_fused_gpu``): the row-chunk height and the group size per thread.

The block is resident on the device in every caller (the basis router and fits), so the sweep measures device-resident inputs only; the host twin ``column_moments_host`` (numpy,
double) is the reference every geometry must agree with, and it is timed with its read-back as the placement a host caller of a resident block would pay. The keys are the row and
column counts: the chunk height decides how many blocks fill the card (a narrow block of few chunks leaves multiprocessors idle; a short chunk adds partial sums to merge), and the
group size trades the per-group double work against the unrolled loads in flight. Until a sweep has run on the host the defaults (8192 rows, groups of 16) stand.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from ._ktc_entry import host_readback_variant

logger = logging.getLogger(__name__)

_SALT = 1
# literal-set-ok: the geometry grid and the dims of this kernel's own sweep, chosen from its measured cost curve (8192 x 16 within 3% of the best at 100000 rows)
_GEOMETRIES = [(2048, 16), (4096, 16), (8192, 16), (16384, 16), (8192, 32), (16384, 32)]
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 100_000, 300_000]  # 300000 x 1000 float32 is 1.2 GB, within the 4 GB card beside the sweep copies
_SWEEP_COLS = [16, 64, 256, 1000]


def _name(rows: int, group: int) -> str:
    """The variant name of a geometry."""
    return f"r{rows}_g{group}"


def _parse(choice: str) -> Optional[tuple]:
    """``(rows_per_chunk, group)`` of a variant name, None for the host twin or an unknown name."""
    if not choice.startswith("r") or "_g" not in choice:
        return None
    try:
        rows, group = choice[1:].split("_g")
        return int(rows), int(group)
    except ValueError as exc:
        logger.debug("unknown column-moments variant %r (%s); host twin used", choice, type(exc).__name__)
        return None


def _stack(res: tuple) -> np.ndarray:
    """The four statistics as one comparable ``(4, m)`` double matrix."""
    return np.vstack([np.asarray(v.get() if hasattr(v, "get") else v, dtype=np.float64) for v in res])  # Intentional float64: comparison matrix


def _moments_twin():
    """The host twin (imported when the sweep runs)."""
    from ._column_moments_fused_gpu import column_moments_host

    return column_moments_host


_host_variant = host_readback_variant(_moments_twin, _stack)


def _device_variant(rows: int, group: int):
    """The fused kernel at one geometry (a host block is uploaded first)."""

    def run(M: Any) -> np.ndarray:
        """The four statistics of ``M`` at this geometry, as a host matrix."""
        import cupy as cp

        from ._column_moments_fused_gpu import column_moments

        return _stack(column_moments(cp, cp.asarray(M), rows_per_chunk=rows, group=group))

    run.__name__ = _name(rows, group)
    return run


def _make_inputs(dims: dict) -> tuple:
    """A float32 block of the swept shape with a large-offset column and a heavy-tailed one (fixed seed)."""
    rng = np.random.default_rng(0)
    n, m = int(dims["n_samples"]), int(dims["n_cols"])
    M = rng.standard_normal((n, m)).astype(np.float32)
    M[:, 0] += 1e4
    if m > 1:
        M[:, 1] = np.exp(M[:, 1])
    return (M,)


def _run_sweep():
    """The per-host sweep of every geometry against the host twin over the row x column grid, device-resident inputs."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants: dict = {"host": _host_variant}
    for rows, group in _GEOMETRIES:
        variants[_name(rows, group)] = _device_variant(rows, group)
    return sweep_backend_grid(
        variants,
        {"n_samples": list(_SWEEP_ROWS), "n_cols": list(_SWEEP_COLS)},
        _make_inputs,
        reference="host",
        residencies=("device",),
        repeats=10,
        equiv_rtol=1e-6,
        equiv_atol=1e-6,
    )


def _fallback(n_samples: int = 0, n_cols: int = 0, **_dims: Any) -> str:
    """Untuned rule: the default geometry."""
    from ._column_moments_fused_gpu import DEFAULT_GROUP, DEFAULT_ROWS_PER_CHUNK

    return _name(DEFAULT_ROWS_PER_CHUNK, DEFAULT_GROUP)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    column_moments_spec: "TunerSpec | None" = kernel_tuner(
        kernel_name="column_moments_fused_geometry",
        variant_fns=(),  # the kernel source is versioned by the salt; every geometry is measured by the sweep
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS), "n_cols": list(_SWEEP_COLS)},
        fallback=_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="column_moments_fused_geometry",
    )
except Exception as e:
    logger.warning("column_moments_fused_geometry: kernel_tuner registration failed, the default geometry stands: %s", e)
    column_moments_spec = None


def tuned_geometry(n: int, m: int) -> Optional[tuple]:
    """``(rows_per_chunk, group)`` the cache picks for an ``(n, m)`` block, or None (no entry, or the host twin won: a resident caller keeps the device defaults); ``choose`` memoizes per dims."""
    if column_moments_spec is None:
        return None
    return _parse(str(column_moments_spec.choose(n_samples=int(n), n_cols=int(m))))


__all__ = ["column_moments_spec", "tuned_geometry"]
