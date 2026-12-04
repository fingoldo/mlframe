"""kernel_tuning_cache choice of the device null draws of the single-column credit test (``_unary_credit_stats_gpu``).

The host and the device draw the same signs for a seed: the host reproduces the card's counter-based splitmix stream in integer arithmetic,
so both sides score identical sign matrices and their statistics agree to float32 rounding. A per-host sweep times the host draw against the
device column (setup and one batch of draws) over the rows x candidates work the chooser receives, and keeps the device only where it is
faster. Until a sweep has been run on the host the untuned rule keeps the host, so the production choice is unchanged.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_CANDIDATE_FORMS = 28
_SWEEP_WORK = [14000, 56000, 280000]
_SWEEP_DRAWS = 64
_SALT = 1
_EQUIV_RTOL = 1e-4
_EQUIV_ATOL = 1e-9
_SPLITMIX_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C2 = np.uint64(0x94D049BB133111EB)


def host_sign_matrix(n: int, k: int, seed: int) -> np.ndarray:
    """The ``(n, k)`` matrix of +1 and -1 signs the card draws for ``seed``: entry ``[i, j]`` is the sign of row ``i`` in draw ``j``."""
    seed_u = np.uint64(int(seed) & 0xFFFFFFFFFFFF)
    j = np.arange(k, dtype=np.uint64)[None, :]
    i = np.arange(n, dtype=np.uint64)[:, None]
    idx = j * np.uint64(n) + i + np.uint64(1)
    with np.errstate(over="ignore"):
        z = seed_u + _SPLITMIX_GAMMA * idx
        z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_C1
        z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_C2
        z = z ^ (z >> np.uint64(31))
    return np.where((z & np.uint64(1)) == np.uint64(1), 1.0, -1.0)


def _host_column_draws(forms, x, q, r, curvature, gate, partialled, seed, k):
    """The statistics of ``k`` sign-flip draws on the host, with the card's sign matrix: ``(max gain, omnibus)`` stacked as a ``(2, k)`` array."""
    from ._unary_credit_stats import _scores

    signs = host_sign_matrix(r.shape[0], int(k), int(seed))
    block = r[:, None] * signs
    block = block - q @ (q.T @ block)
    s = _scores(forms, x, q, block, partialled)
    null_gains = s[1:] - s[0][None, :]
    omnibus = ((curvature.T @ block) ** 2).sum(axis=0) / np.maximum(np.einsum("ij,ij->j", block, block), 1e-300) if curvature.shape[1] else np.zeros(int(k))
    return np.vstack([null_gains[gate].max(axis=0), omnibus])


def _device_column_draws(forms, x, q, r, curvature, gate, partialled, seed, k):
    """The same statistics from the device column draw (setup and one batch), as a ``(2, k)`` host array."""
    import cupy as cp

    from ._unary_credit_stats_gpu import column_draw_stats_dev

    draw = column_draw_stats_dev(partialled, q, r, curvature, gate, seed=int(seed))
    max_gains, omnibus = draw(int(k))
    cp.cuda.Stream.null.synchronize()
    return np.vstack([max_gains, omnibus])


def _make_draw_inputs(dims: dict):
    """A column, two other columns and a target with a cube-root effect over ``n = n_samples // 28`` rows, with the partialled candidates
    and the curvature basis of the credit test, for one batch of ``_SWEEP_DRAWS`` draws."""
    from ._unary_credit_stats import CANDIDATES, _orthonormal_design, _partialled, candidate_forms, curvature_basis, gate_mask

    n = int(dims["n_samples"]) // _CANDIDATE_FORMS
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 4.0, n)
    others = [rng.standard_normal(n), rng.standard_normal(n)]
    y = np.cbrt(x) + 0.4 * others[0] + 0.1 * rng.standard_normal(n)
    forms = candidate_forms(x, CANDIDATES)
    q = _orthonormal_design([*others, np.asarray(x, dtype=np.float64)], n)  # Intentional float64: the sweep data is double, the dtype of the host kernel it times
    yc = np.asarray(y, dtype=np.float64)
    r = yc - q @ (q.T @ yc)
    return (forms, x, q, r, curvature_basis(x, q), gate_mask(forms), _partialled(forms, x, q), 0, _SWEEP_DRAWS)


def _run_draw_sweep():
    """The per-host sweep of the host draw against the device column over the work of the chooser, reference ``host``."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants = {"host": _host_column_draws, "device": _device_column_draws}
    return sweep_backend_grid(
        variants,
        {"n_samples": list(_SWEEP_WORK)},
        _make_draw_inputs,
        reference="host",
        repeats=10,
        equiv_rtol=_EQUIV_RTOL,
        equiv_atol=_EQUIV_ATOL,
    )


def _draw_fallback_choice(n_samples: int) -> str:
    """Untuned rule: the host draw (the device stays off until a sweep on this host has measured it faster)."""
    return "host"


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    column_null_spec: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_credit_column_null_backend",
        variant_fns=(),  # both sides are measured by the sweep; the reference is the host draw
        tuner=_run_draw_sweep,
        axes={"n_samples": list(_SWEEP_WORK)},
        fallback=_draw_fallback_choice,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_credit_column_null_backend",
    )
except Exception as e:
    logger.warning("fe_credit_column_null_backend: kernel_tuner registration failed, tuning disabled for this kernel: %s", e)
    column_null_spec = None


__all__ = ["column_null_spec", "host_sign_matrix"]
