"""kernel_tuning_cache choice of the row-chunk height of the column-tiled |corr| kernel (``_abs_corr_tiled_gpu``).

The grid of ``abs_corr_tiled`` is (column tiles of 32) x (row chunks), so a narrow candidate block in 8192-row chunks launched a handful of blocks: 40 columns of 30000 rows ran 8 blocks on a
six-multiprocessor card, 0.3 ms per call where the bytes allow a tenth of that. A shorter chunk fills the card at the price of more partial sums to add. The block is resident in every caller (the basis
router scores its candidate matrices on the device), so the sweep measures device-resident inputs; the numpy |corr| ``abs_corr_host`` is the reference every height must agree with. Until a sweep has run on
the host the default height (8192 rows) stands.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

_SALT = 1
# literal-set-ok: the chunk heights of this kernel's own sweep, from 1024 (many blocks for a narrow block) to 16384 (few partial sums for a wide one)
_HEIGHTS = [1024, 2048, 4096, 8192, 16384]
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 100_000, 300_000]
# literal-set-ok: column grid of this kernel's own sweep (the tiled kernel serves 32 columns and more)
_SWEEP_COLS = [32, 64, 256, 1000]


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
        logger.debug("unknown abs-corr variant %r (%s); the default height is used", choice, type(exc).__name__)
        return None


def abs_corr_host(cand: np.ndarray, yc: np.ndarray, mu: np.ndarray, syy: float) -> np.ndarray:
    """The numpy twin of ``abs_corr_tiled``: ``|sum (v - mu) yc| / sqrt(sum (v - mu)^2 * syy)`` per column in double, -1.0 for a degenerate column, 0.0 for a vanishing denominator."""
    d = np.asarray(cand, dtype=np.float64) - np.asarray(mu, dtype=np.float64)  # Intentional float64: the reference sums in double
    scc = (d * d).sum(axis=0)
    scy = (d * np.asarray(yc, dtype=np.float64)[:, None]).sum(axis=0)  # Intentional float64: the reference sums in double
    den = np.sqrt(scc * float(syy))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(den > 1e-300, np.abs(scy / np.where(den > 1e-300, den, 1.0)), 0.0)
    return np.where(np.isfinite(corr) & (np.sqrt(scc) > 1e-12), corr, -1.0)


def _host_variant(cand: Any, yc: Any, mu: Any, syy: Any) -> np.ndarray:
    """The host twin on read-back inputs."""
    get = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)  # noqa: E731
    return abs_corr_host(get(cand), get(yc), get(mu), float(get(syy)))


_host_variant.__name__ = "host"


def _device_variant(rows: int):
    """The tiled kernel at one chunk height."""

    def run(cand: Any, yc: Any, mu: Any, syy: Any) -> np.ndarray:
        """The |corr| of ``cand`` at this height, as a host vector."""
        import cupy as cp

        from ._abs_corr_tiled_gpu import abs_corr_tiled

        return cp.asnumpy(abs_corr_tiled(cp, cp.asarray(cand), cp.asarray(yc), cp.asarray(mu), cp.asarray(syy), rows_per_chunk=rows))

    run.__name__ = _name(rows)
    return run


def _make_inputs(dims: dict) -> tuple:
    """A float32 candidate block of the swept shape (one column correlated with the target, one large-offset column), the centred target, the column means and the target's sum of squares (fixed seed)."""
    rng = np.random.default_rng(0)
    n, m = int(dims["n_samples"]), int(dims["n_cols"])
    y = rng.standard_normal(n)
    cand = rng.standard_normal((n, m)).astype(np.float32)
    cand[:, 0] = (y + 0.5 * rng.standard_normal(n)).astype(np.float32)
    cand[:, 1] += 1e3
    yc = (y - y.mean()).astype(np.float32)
    mu = cand.astype(np.float64).mean(axis=0).astype(np.float32)  # Intentional float64: the column means in double, stored in the block's type as the callers pass them
    syy = np.array([float((yc.astype(np.float64) ** 2).sum())])  # Intentional float64: the target's sum of squares is a double scalar
    return cand, yc, mu, syy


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
        equiv_rtol=1e-6,
        equiv_atol=1e-6,
    )


def _fallback(n_samples: int = 0, n_cols: int = 0, **_dims: Any) -> str:
    """Untuned rule: the default height."""
    from ._abs_corr_tiled_gpu import DEFAULT_ROWS_PER_CHUNK

    return _name(DEFAULT_ROWS_PER_CHUNK)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    abs_corr_tiled_spec: "TunerSpec | None" = kernel_tuner(
        kernel_name="abs_corr_tiled_geometry",
        variant_fns=(),  # the kernel source is versioned by the salt; every height is measured by the sweep
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS), "n_cols": list(_SWEEP_COLS)},
        fallback=_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="abs_corr_tiled_geometry",
    )
except Exception as e:
    logger.warning("abs_corr_tiled_geometry: kernel_tuner registration failed, the default height stands: %s", e)
    abs_corr_tiled_spec = None


def tuned_rows_per_chunk(n: int, m: int) -> Optional[int]:
    """The chunk height the cache picks for an ``(n, m)`` block, or None (no entry, or the host twin won: a resident caller keeps the device default); ``choose`` memoizes per dims."""
    if abs_corr_tiled_spec is None:
        return None
    return _parse(str(abs_corr_tiled_spec.choose(n_samples=int(n), n_cols=int(m))))


__all__ = ["abs_corr_host", "abs_corr_tiled_spec", "tuned_rows_per_chunk"]
