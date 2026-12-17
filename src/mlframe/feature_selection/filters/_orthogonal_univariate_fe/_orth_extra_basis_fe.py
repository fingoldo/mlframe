"""Extra-basis univariate FE: B-spline + (adaptive / chirp) Fourier columns.

Complementary to the orthogonal-polynomial univariate path: each source column can emit cubic B-spline basis columns (sharp local threshold rules) and Fourier
sin/cos columns (periodic / chirp patterns), with an optional held-out-validated adaptive-frequency + quadratic-argument-chirp detector. The shared univariate
scaffolding (``_dedup_collinear_source_cols``, ``score_features_by_mi_uplift``) lives in the parent module ``_orthogonal_univariate_fe`` and is lazy-imported
in-body to avoid a cycle.


Backends and memory (2026-11-16): the columns of one call are emitted in column blocks (one fit and one basis matrix per source column and basis, never the whole candidate set at once), and the device-born path
(``_orth_extra_basis_fe_generate`` with ``_extra_basis_resident``) builds them block by block on the device from the resident source columns, under the VRAM cushion of the resident-operand cache; the host path runs
the njit kernels of this module and its carved helpers. ``audits/2026-10-22/profiles/_orth_extra_basis_fe.md`` has the measured figures (2026-11-16 section)."""
from __future__ import annotations


import os
from typing import Optional, Sequence

import numba
import numpy as np

from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._fe_frame_ops import fe_std_below
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from numba import prange

from mlframe.feature_selection.filters.hermite_fe.shared import (
    detect_heavy_tail as _detect_heavy_tail, robust_axis_enabled as _robust_axis_enabled, robust_lo_hi as _robust_lo_hi,
)
from ._fourier_core_cycles import core_span

__all__ = [
    "generate_extra_basis_features",  # noqa: F822 - bound lazily via module __getattr__ below
    "hybrid_orth_extra_basis_fe_with_recipes",  # noqa: F822 - bound lazily via module __getattr__ below
]


# Backlog #13: ``"wavelet"`` adds the Haar / localized multiresolution basis alongside the global Fourier + fixed-knot spline. Its legs are
# held-out-scale-selected in ``_wavelet_basis_fe`` and emitted here so the extra-basis path (``fe_hybrid_orth_enable`` / ``extra_bases``) can route them through
# the same MI-uplift gate. The standalone default-on stage (``fe_wavelet_enable``) reuses the same generator + recipe builder.
_EXTRA_BASIS_KINDS = ("spline", "fourier", "wavelet")


from ._orth_extra_basis_fe_helpers import (  # noqa: F401  -- carved helpers
    logger,
    _corr_sq_reductions_njit,
    _corr_sq_centered,
    _periodogram_power,
    _POWER_CENTERED_PAR_MIN_N,
    _POWER_CENTERED_PAR_NBLOCKS,
    _power_centered_fused_par_njit,
    _power_centered_batch_njit,
    _power_centered,
    _refine_peak_freq,
    _deflate_sincos,
    _greedy_fourier_frequency_search,
)
import logging
from mlframe.utils.log_throttle import log_throttle


def _fit_spline_for_col(x: np.ndarray, n_inner_knots: int):
    """Returns (knots, lo, hi, num_basis_cols). Lazy delegate to recipes module so the knot-vector layout stays in one place.

    Knots are placed at QUANTILES of x (unsupervised). bench-rejected
: a TARGET-SUPERVISED knot strategy (knots at a shallow x->y
    tree's splits / conditional-mean curvature) was benchmarked and REJECTED.
    (1) In the real MRMR pipeline NO spline column - quantile OR supervised -
    survives the MI-uplift gate, so the support is byte-identical with either strategy (the gate, not knot placement, is the binding constraint; and supervised
    knots score LOWER at the gate - narrower, individually-lower-MI basis columns). (2) Even at the raw block level the win reverses by shape:
    supervised wins a narrow bump (|corr| 0.884 vs 0.614) but LOSES a sharp step
    (0.793 vs 0.931) and kink (0.719 vs 0.933). (3) The one shape it helps is already recovered by the default-on Fourier multitone. Leak-safety would have held
    (knots baked into the recipe, replay reads only knots/lo/hi), but moot. Don't add fe_spline_knot_strategy="supervised".
    (D:/Temp/item7_supervised_knots_findings.md)
    """
    from mlframe.feature_selection.filters.engineered_recipes.shared import bspline_basis_values as _bspline_basis_values, fit_spline_knots as _fit_spline_knots  # noqa: F401
    knots, lo, hi = _fit_spline_knots(x, n_inner_knots, degree=3)
    # Number of cubic B-spline basis functions = len(knots) - degree - 1.
    n_basis = len(knots) - 3 - 1
    return knots, lo, hi, n_basis


def _fit_fourier_for_col(x: np.ndarray):
    """Returns (lo, span). Min-max normalise x so one period covers data range.

    OUTLIER-ROBUST (gated): on a heavy-tailed column the raw min/max span blows up ~1000x, so 99% of the data collapses into a sliver of one period near z=0 - the
    sin/cos legs go flat there and carry an outlier-inflated MI while a single new extreme value in production shifts the whole axis. When the shared heavy-tail
    detector trips, fit lo/span from the inner-quantile core instead so the bulk of the data spans a full period; the few clipped extremes fall outside [0, 1] and
    sin/cos simply wrap them (bounded, harmless), no longer stretching the scale for everyone. Byte-identical to the legacy raw min/max path on clean columns (gate
    OFF). The returned (lo, span) are baked into the recipe and replayed verbatim at transform time, so fit and replay stay consistent automatically."""
    x = np.asarray(x, dtype=_crit_np_dtype())
    finite = np.isfinite(x)
    if not finite.any():
        return 0.0, 1.0
    if _robust_axis_enabled() and _detect_heavy_tail(x):
        lo, hi = _robust_lo_hi(x)
        span = max(hi - lo, 1e-12)
        return lo, span
    lo = float(np.min(x[finite]))
    hi = float(np.max(x[finite]))
    span = max(hi - lo, 1e-12)
    return lo, span


@numba.njit(cache=True, nogil=True)
def _chirp_fit_kernel(x: np.ndarray) -> tuple:
    """``(n_finite, mean, std, lo, hi)`` of the chirp axis of ``x``: the mean and standard deviation of the finite entries and the extremes of ``u = sign(z) * z**2``, ``z = (x - mean) / std``,
    in three passes over the rows without temporaries and without the interpreter lock. The moments are accumulated in double precision (the numpy form of a float32 column accumulates in float32).
    """
    n = x.shape[0]
    count = 0
    total = 0.0
    for i in range(n):
        v = x[i]
        if np.isfinite(v):
            count += 1
            total += v
    if count == 0:
        return 0, 0.0, 1.0, 0.0, 0.0
    mean = total / count
    sq = 0.0
    for i in range(n):
        v = x[i]
        if np.isfinite(v):
            d = v - mean
            sq += d * d
    std = np.sqrt(sq / count)
    std = std if std > 1e-12 else 1.0
    lo = np.inf
    hi = -np.inf
    for i in range(n):
        v = x[i]
        if np.isfinite(v):
            z = (v - mean) / std
            u = np.sign(z) * (z * z)
            if u < lo:
                lo = u
            if u > hi:
                hi = u
    return count, mean, std, lo, hi


def _fit_chirp_warp_for_col(x: np.ndarray):
    """Fit the QUADRATIC-ARGUMENT ("chirp") warp params on ``x``.

    The chirp axis is ``u = sign(z) * z**2`` where ``z = (x - mean) / std``. Squaring the STANDARDISED z (signed, so the map stays monotone and one-to-one across
    the whole real line rather than folding ``x`` and ``-x`` together) turns an oscillation whose frequency GROWS with the argument (``y ~ sin(2*pi*f*z**2)``) into
    a STATIONARY-frequency sinusoid in ``u`` - which the existing periodogram peak-search then locks onto. A Fourier on the
    LINEAR argument cannot represent a frequency that grows with z (Phase-0 bench:
    linear multitone R^2 0.07-0.53 vs chirp warp 0.88 on a fast chirp f=2.5).

    Returns ``(mean, std, lo, span)``:
    * ``mean`` / ``std`` - standardisation of x into z (fit on the finite subset).
    * ``lo`` / ``span``  - min / range of ``u`` so ``(u - lo) / span`` lands the
      warped axis in [0, 1], matching the linear emitter's z normalisation so the
      same coarse frequency grid applies.

    All four are baked into the recipe at fit time and replayed verbatim at transform time (no y, so leakage-free)."""
    x = np.ascontiguousarray(np.asarray(x, dtype=_crit_np_dtype()))
    count, mean, std, lo, hi = _chirp_fit_kernel(x)
    if count == 0:
        return 0.0, 1.0, 0.0, 1.0
    return float(mean), float(std), float(lo), max(float(hi - lo), 1e-12)


@numba.njit(cache=True, nogil=True)
def _chirp_axis_njit(x: np.ndarray, mean: float, std: float, lo: float, span: float) -> np.ndarray:
    """Fused single-pass core of :func:`_chirp_axis`. NO fastmath (the ops - subtract, divide, sign, square, divide - run in the SAME IEEE order as the numpy
    expression), so the result is BIT-IDENTICAL to the numpy path (verified 0.0 max-abs-diff over 1e5 random rows); the win is dropping the three length-n numpy
    temporaries (z, u, and the two intermediate arrays) for one fused C loop."""
    ds = std if std > 1e-12 else 1e-12
    sp = span if span > 1e-12 else 1e-12
    # Intentional float64: output buffer of the extra basis evaluator, kept in double so fit and replay match
    out = np.empty(x.shape[0], dtype=np.float64)
    for i in range(x.shape[0]):
        z = (x[i] - mean) / ds
        u = np.sign(z) * (z * z)
        out[i] = (u - lo) / sp
    return out


def _chirp_axis(x: np.ndarray, mean: float, std: float, lo: float, span: float) -> np.ndarray:
    """Apply the stored chirp warp: x -> z=(x-mean)/std -> u=sign(z)*z**2 -> (u-lo)/span. Pure function of the fit-time params - the single source of truth shared by
    fit-time detection (``generate_extra_basis_features``) and transform-time replay (``_apply_orth_fourier``) so both produce a bit-identical axis. The per-element
    math is a fused njit loop (:func:`_chirp_axis_njit`, no fastmath) - bit-identical to the numpy expression but with no length-n intermediate temporaries."""
    x = np.ascontiguousarray(np.asarray(x, dtype=_crit_np_dtype()).ravel())
    return np.asarray(_chirp_axis_njit(x, float(mean), float(std), float(lo), float(span)))


class _CoarseBasis(list):
    """The per-frequency ``(sin_centered, sin_ss, cos_centered, cos_ss)`` rows, plus ``matrices`` (the ``(nf, n)`` sin / cos blocks and the SS vectors they are rows of)
    when the njit build made them, so the greedy search scores every grid frequency with one matrix-vector product per block."""

    matrices: "Optional[tuple]" = None


@numba.njit(parallel=True, fastmath=True, cache=True, nogil=True)
def _coarse_basis_njit(z: np.ndarray, freqs: np.ndarray) -> tuple:
    """Build the per-frequency centered sin/cos coarse basis in ONE fused prange-over-freqs pass.

    Returns ``(sin_centered (nf,n), cos_centered (nf,n), sin_ss (nf,), cos_ss (nf,))`` - the same four quantities the numpy build loop produces per grid frequency,
    but with the sin/cos transcendentals + the mean / sum-of-squares reductions fused into a single njit kernel parallelised across the frequencies. The sequential
    per-element reduction differs from numpy's pairwise summation by ~1e-13 (single-ULP class), so this is dispatched only on the held-out Fourier detector's coarse
    sweep, whose ``best_f`` argmax is re-localised by ``_refine_peak_freq`` and whose end-to-end MRMR selection is verified byte-identical; the exact numpy path
    stays as the fallback."""
    nf = freqs.shape[0]
    n = z.shape[0]
    sc = np.empty((nf, n))
    cc = np.empty((nf, n))
    sss = np.empty(nf)
    css = np.empty(nf)
    for fi in prange(nf):
        f = freqs[fi]
        smean = 0.0
        cmean = 0.0
        sbuf = np.empty(n)
        cbuf = np.empty(n)
        for i in range(n):
            ang = 2.0 * np.pi * f * z[i]
            s = np.sin(ang)
            c = np.cos(ang)
            sbuf[i] = s
            cbuf[i] = c
            smean += s
            cmean += c
        smean /= n
        cmean /= n
        s_ss = 0.0
        c_ss = 0.0
        for i in range(n):
            sv = sbuf[i] - smean
            cv = cbuf[i] - cmean
            sc[fi, i] = sv
            cc[fi, i] = cv
            s_ss += sv * sv
            c_ss += cv * cv
        sss[fi] = s_ss
        css[fi] = c_ss
    return sc, cc, sss, css


@numba.njit(parallel=True, fastmath=True, cache=True, nogil=True)
def _coarse_basis_recur_njit(z: np.ndarray, step: float, nf: int) -> tuple:
    """``_coarse_basis_njit`` for the uniform grid ``(k + 1) * step``, k < nf: one sin / cos per row, the higher multiples by the Chebyshev recurrence
    ``s_{k+1} = 2 cos(t) s_k - s_{k-1}`` (and the same for cos). The values differ from the direct sin / cos in the last bits (the error grows about
    linearly in k); the means and sums of squares are then formed per frequency in the same row order as ``_coarse_basis_njit``."""
    n = z.shape[0]
    sc = np.empty((nf, n))
    cc = np.empty((nf, n))
    sss = np.empty(nf)
    css = np.empty(nf)
    for i in prange(n):
        t = 2.0 * np.pi * step * z[i]
        s1 = np.sin(t)
        c1 = np.cos(t)
        two_c = 2.0 * c1
        s_prev, c_prev = 0.0, 1.0
        s_cur, c_cur = s1, c1
        for k in range(nf):
            sc[k, i] = s_cur
            cc[k, i] = c_cur
            s_next = two_c * s_cur - s_prev
            c_next = two_c * c_cur - c_prev
            s_prev, c_prev = s_cur, c_cur
            s_cur, c_cur = s_next, c_next
    for fi in prange(nf):
        smean = 0.0
        cmean = 0.0
        for i in range(n):
            smean += sc[fi, i]
            cmean += cc[fi, i]
        smean /= n
        cmean /= n
        s_ss = 0.0
        c_ss = 0.0
        for i in range(n):
            sv = sc[fi, i] - smean
            cv = cc[fi, i] - cmean
            sc[fi, i] = sv
            cc[fi, i] = cv
            s_ss += sv * sv
            c_ss += cv * cv
        sss[fi] = s_ss
        css[fi] = c_ss
    return sc, cc, sss, css


def _uniform_grid_step(grid) -> float:
    """``step`` when ``grid`` is exactly ``(k + 1) * step`` for k = 0.., else 0 (the recurrence build applies only then; ``MLFRAME_FOURIER_COARSE_RECUR=0`` turns it off)."""
    if len(grid) < 2 or os.environ.get("MLFRAME_FOURIER_COARSE_RECUR", "1").strip() == "0":
        return 0.0
    step = float(grid[0])
    if step <= 0.0 or any(float(g) != (k + 1) * step for k, g in enumerate(grid)):
        return 0.0
    return step


# Parallel path wins from ~n>=4k (thread spawn amortised by the per-element transcendental work); below it the
# serial numpy ufunc path is faster (see the bench-rejection note in _power_centered).
# Fixed contiguous-block count for the parallel periodogram reduction. Process- AND thread-count-STABLE:
# the row range is split into a constant ``_POWER_CENTERED_PAR_NBLOCKS`` contiguous blocks regardless of how many numba threads run, each block sums its six
# accumulators SERIALLY (so a block's partial is exact for that block), the prange parallelises ACROSS blocks, and the per-block partials are combined in a FIXED
# 0..NB-1 order afterwards. Because both the within-block order and the cross-block combine order are independent of the thread schedule, the float result is
# bit-identical across thread counts / process starts - unlike a numba auto-reduction over ``prange(n)``, whose per-thread partial-combine order drifts in the low
# ULPs with the thread count and silently flips razor-tie frequency-rank selections downstream (_refine_peak_freq argmax).
def _build_coarse_basis(z_tr: np.ndarray, grid: list[float]) -> list:
    """Coarse-grid sin/cos bases on TRAIN as ``(sin_centered, sin_ss, cos_centered, cos_ss)`` per grid frequency."""
    # Precompute the coarse-grid sin/cos bases on TRAIN once: they depend only on z, not y, so deflation iterations reuse them (cProfile: the per-freq np.sin/np.cos +
    # np.corrcoef was the dominant cost at p=200; this drops the coarse sweep to a centered dot product per cached basis).
    # bench-attempt-rejected (2026-06-13): batching the coarse-basis build (and the refine-peak scan) into one ``np.outer`` + matrix ``np.sin``/``np.cos`` eval LOSES
    # at the scene train-slice sizes - the m*n temporary's allocation + memory-bandwidth cost dominates the saved per-call overhead (0.5-0.7x at n>=1100, only winning
    # at n~533), and the ``axis=1`` reduction shifts power by ~1e-12. benches:
    # src/mlframe/feature_selection/_benchmarks/bench_coarse_basis_batched.py, src/mlframe/feature_selection/_benchmarks/bench_refine_peak_batched.py.
    # The shipped win is the per-call no-alloc rewrite of ``_corr_sq_centered`` instead.
    # bench-attempt-rejected (2026-06-13): storing RAW sin/cos + centered SS (``raw@raw - sum(raw)^2/n``) to skip the two ``s - s.mean()`` / ``c - c.mean()``
    # temporaries per freq (the same no-alloc identity shipped in ``_corr_sq_centered``) is bit-identical to ~1e-15 BUT NEUTRAL at the detector level: same-process
    # A/B of the full detector at n=1667 chirp48 was 3.645 -> 3.644ms (1.000x). The build is only ~37% of the detector and the alloc-savings are swamped by the
    # dominant sin/cos+dot cost. Isolated build-loop bench is pure noise (0.47x-2.35x scatter). bench:
    # src/mlframe/feature_selection/_benchmarks/bench_coarse_basis_nocenter.py. Coarse-basis build (the detector's dominant own-frame cost: scene n=12000 cProfile
    # 1.050s/68 calls). The per-freq numpy sin/cos + center + SS loop fuses into ONE njit(parallel=True) prange-over-freqs kernel (iter52): the transcendentals +
    # reductions run in machine code, parallelised across the 16/48 grid frequencies. Measured 2.45-9.2x warm over the numpy loop across n=533..8000
    # (bench_coarse_basis_njit_parallel). The fused reduction shifts the sin/cos SS by ~1e-13 (single-ULP, sequential-vs-pairwise sum) which only perturbs the
    # coarse-sweep ``best_f`` argmax that ``_refine_peak_freq`` re-localises - end-to-end MRMR scene selection is byte-identical. Set
    # ``MLFRAME_FOURIER_COARSE_BASIS_EXACT=1`` to force the exact numpy build.
    _coarse_basis = _CoarseBasis()  # (sin_centered, sin_ss, cos_centered, cos_ss) per grid freq
    _use_exact_basis = os.environ.get("MLFRAME_FOURIER_COARSE_BASIS_EXACT", "") == "1"
    if not _use_exact_basis and len(grid) > 0 and z_tr.size > 0:
        _step = _uniform_grid_step(grid)
        # Both kernels are parallel=True prange loops, and this build runs on the FE fan-out threads: hold the process-wide guard
        # so two threads never enter a parallel region at once (macOS aborts on that; see mlframe._numba_parallel_guard).
        with parallel_kernel_entry():
            if _step > 0.0:
                _sc_m, _cc_m, _sss, _css = _coarse_basis_recur_njit(np.ascontiguousarray(z_tr), _step, len(grid))
            else:
                _sc_m, _cc_m, _sss, _css = _coarse_basis_njit(np.ascontiguousarray(z_tr), np.asarray(grid, dtype=_crit_np_dtype()))
        _coarse_basis = _CoarseBasis((_sc_m[gi], float(_sss[gi]), _cc_m[gi], float(_css[gi])) for gi in range(len(grid)))
        _coarse_basis.matrices = (_sc_m, _sss, _cc_m, _css)
    else:
        for f in grid:
            ang = 2.0 * np.pi * f * z_tr
            s = np.sin(ang); c = np.cos(ang)
            sc = s - s.mean(); cc = c - c.mean()
            _coarse_basis.append((sc, float(sc @ sc), cc, float(cc @ cc)))
    return _coarse_basis


def _polynomial_detrend(z_tr: np.ndarray, z_va: np.ndarray, y_tr: np.ndarray, y_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detrend ``y`` by a cubic in ``z`` fit on TRAIN and applied to VAL; returns the residual ``(y_tr, y_va)``."""
    # POLYNOMIAL DETREND: regress y on [1, z, z^2, z^3] and run detection on the RESIDUAL. A monotone / smooth trend (the linear-additive target ``y = sign(x1 +
    # 0.7*x2)``) has HIGH periodogram power at LOW frequencies because a sub-1-cycle sinusoid mimics a monotone ramp - so the raw periodogram would FALSE-POSITIVE a
    # "frequency" on a non-periodic target (the linear fixture emitted a spurious ``x1__sin0.75``). A low-degree polynomial in z ABSORBS any such trend, so its
    # z-frequency power collapses to ~0 after detrending (measured 0.689 -> 0.002), while a genuine oscillation - which a cubic CANNOT express - is left intact
    # (sin(5.3x) power 0.94 retained). The cubic coefficients are fit on TRAIN and APPLIED to VAL (no val leakage); this is the discriminator that separates
    # "arbitrary-period oscillation" from "smooth trend the poly basis already covers".
    _V_tr = np.vander(z_tr, 4)  # [z^3, z^2, z, 1]
    try:
        # normal-eq solve on the 4-col cubic Vandermonde (faster than SVD lstsq); lstsq fallback keeps
        # the rank-robustness for a degenerate z (constant/near-constant column).
        try:
            _poly_coef = np.linalg.solve(_V_tr.T @ _V_tr, _V_tr.T @ y_tr)
        except np.linalg.LinAlgError:
            _poly_coef, *_ = np.linalg.lstsq(_V_tr, y_tr, rcond=None)
        y_tr = y_tr - _V_tr @ _poly_coef
        y_va = y_va - np.vander(z_va, 4) @ _poly_coef
    except np.linalg.LinAlgError as e:
        log_throttle(logger, "_orth_extra_basis_fe._polynomial_detrend", logging.WARNING, "_polynomial_detrend: cubic fit failed (%s); detecting on the undetrended target", e)
    return y_tr, y_va


def _split_and_cap_fourier(z01: np.ndarray, y: np.ndarray, n: int) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Seeded 2/3 train - 1/3 held-out split (row-subsampled above the detect cap); None when a slice is too small or constant. Returns ``(z_tr, z_va, y_tr, y_va)``."""
    # SEEDED held-out split (P1-5): a plain ``idx % 3`` stride leaks under sorted / periodic row order (every 3rd row is then highly correlated with its train
    # neighbours -> the "held-out" gate is not honest and a chance frequency clears the floor). A fixed-seed permutation picks a row-order-INDEPENDENT 1/3, so the
    # split is robust however the caller ordered the rows; deterministic (seed 0).
    val_mask = np.zeros(n, dtype=bool)
    val_mask[np.random.default_rng(0).permutation(n)[: n // 3]] = True
    train_mask = ~val_mask
    z_tr, z_va = z01[train_mask], z01[val_mask]
    y_tr = y[train_mask].copy()
    y_va = y[val_mask].copy()
    if z_tr.size < 16 or z_va.size < 8:
        return None
    # Frequency DETECTION is a proposal heuristic; at very large n the coarse-basis (grid x n) sin/cos planes dominate memory (a 1M-row fit OOMs building (25, ~667k)
    # planes per column). A uniform random ROW-subsample preserves the (z, y) joint distribution the detector fits sin(2*pi*f*z) to, so it recovers the same dominant
    # frequencies at a fraction of the memory. Cap via MLFRAME_FOURIER_DETECT_MAX_N (0 = no cap; default 200k is ample for dominant-frequency detection). Seeded local
    # Generator -> deterministic + NO global-RNG contamination. Below the cap: untouched.
    from .._fourier_detect_cap import get_fourier_detect_max_n
    _fdet_cap = get_fourier_detect_max_n()
    if _fdet_cap > 0 and z_tr.size > _fdet_cap:
        _fdet_rng = np.random.default_rng(0xF0F0_1234)
        _sub_tr = _fdet_rng.choice(z_tr.size, size=_fdet_cap, replace=False)
        z_tr = np.ascontiguousarray(z_tr[_sub_tr]); y_tr = np.ascontiguousarray(y_tr[_sub_tr])
        _va_cap = max(8, _fdet_cap // 2)
        if z_va.size > _va_cap:
            _sub_va = _fdet_rng.choice(z_va.size, size=_va_cap, replace=False)
            z_va = np.ascontiguousarray(z_va[_sub_va]); y_va = np.ascontiguousarray(y_va[_sub_va])
    if float(np.std(y_tr)) < 1e-12 or float(np.std(y_va)) < 1e-12:
        return None
    return z_tr, z_va, y_tr, y_va


def _try_gpu_fourier_detect(z01: np.ndarray, y: np.ndarray, f_grid: Sequence[float], min_val_corr: float, min_rows: int, max_freqs: int) -> Optional[list[float]]:  # audit-exempt: duplicate_function_body_subset -- one-call wrapper; the match is the GPU dispatch call, not copied detector logic
    """Run the GPU-resident detector when the resident flag is on; None when it is off, unavailable, or hit a genuine device fault (caller falls back to CPU)."""
    # GPU-RESIDENT dispatch (residency contract, not a wall win): under the resident flag (MLFRAME_FE_GPU_STRICT + MLFRAME_FE_GPU_STRICT_RESIDENT) keep the column
    # operand + target resident on the device and run the deflation loop on cupy. Selection-equivalent to (NOT byte-identical with) this CPU path within the
    # coarse-grid tolerance. Any cupy/device error falls through to the CPU njit path below, so the default (flag-off) path is byte-identical and a GPU fault never
    # breaks a fit. See the bench-note: this twin is EXPECTED slower on small-n / sequential-loop HW and that is a PASS by the residency contract.
    try:
        from .._gpu_strict_fe._entry import fe_gpu_strict_resident_enabled as _fourier_resident_flag_on
    except ImportError:
        _fourier_resident_flag_on = None  # type: ignore[assignment]
    if _fourier_resident_flag_on is not None and _fourier_resident_flag_on():
        # Import stays broad-guarded (cupy/twin may be absent); the CALL is narrowed to genuine device/linalg faults so a real twin logic/shape bug
        # (ValueError/KeyError/IndexError) propagates to tests instead of silently degrading to CPU as a "device fallback".
        try:
            from ._fourier_detect_gpu_resident import detect_fourier_freqs_for_col_gpu
            from .._fourier_detect_cap import get_fourier_detect_max_n
            _twin_ready = True
        except ImportError:
            _twin_ready = False
        if _twin_ready:
            _dev_errs: list = []
            try:
                _dev_errs.append(np.linalg.LinAlgError)
                import cupy as _cp
                _dev_errs.append(_cp.cuda.runtime.CUDARuntimeError)
                _dev_errs.append(_cp.cuda.memory.OutOfMemoryError)
                # FIX4: cuSOLVER/cuBLAS faults from cp.linalg.solve/lstsq subclass plain RuntimeError, NOT CUDARuntimeError -> omitting them would crash instead of falling back.
                # getattr so an absent symbol can't break the tuple builder.
                from cupy_backends.cuda.libs import cusolver as _cusolver
                _dev_errs.append(getattr(_cusolver, "CUSOLVERError", None))
                from cupy_backends.cuda.libs import cublas as _cublas
                _dev_errs.append(getattr(_cublas, "CUBLASError", None))
            except Exception as e:  # nosec B110 - optional dependency import guard
                logger.debug("cusolver/cublas error-type import probe failed: %s", e)
            _dev_errs = [e for e in _dev_errs if isinstance(e, type) and issubclass(e, BaseException)]
            try:
                return detect_fourier_freqs_for_col_gpu(
                    z01, y, f_grid=f_grid, min_val_corr=min_val_corr, min_rows=min_rows,
                    max_freqs=max_freqs, fourier_detect_max_n=get_fourier_detect_max_n(),
                )
            except tuple(_dev_errs) as _exc:  # genuine cupy/device/linalg fault -> CPU njit path (byte-identical default); logic bugs propagate
                log_throttle(logger, "_orth_extra_basis_fe._try_gpu_fourier_detect", logging.WARNING, "GPU-resident Fourier detector failed (%s: %s); using the CPU detector", type(_exc).__name__, _exc)
    return None


def _detect_fourier_freqs_for_col(
    z01: np.ndarray,
    y: np.ndarray,
    *,
    f_grid: Sequence[float],
    min_val_corr: float = 0.15,
    min_rows: int = 800,
    max_freqs: int = 4,
) -> list[float]:
    """MULTI-FREQUENCY adaptive detector.

    Returns the list of held-out-validated dominant z-space frequencies of ``y`` as a function of ``z01`` - the multitone generalisation of
    :func:`_detect_fourier_freq_for_col`. Real signals routinely superpose
    several arbitrary-period oscillations (``sin(3.7x) + sin(5.3x) + sin(6.8x)``); detecting only the single dominant frequency leaves a Ridge on the support unable
    to recover the sum.

    Before any frequency search the target is POLYNOMIAL-DETRENDED: y is regressed on ``[1, z, z^2, z^3]`` (cubic coefficients fit on TRAIN, applied to VAL) and
    detection runs on the RESIDUAL. A monotone / smooth trend (the linear-additive ``y = sign(x1 + 0.7*x2)``) has high LOW-frequency periodogram power because a
    sub-1-cycle sinusoid mimics a ramp; the cubic absorbs it so its z-frequency power collapses to ~0, while a genuine oscillation (which a cubic cannot express) is
    left intact. This is the discriminator that separates "arbitrary-period oscillation" from "trend the poly basis covers".

    Each iteration then:

    * picks the coarse peak by periodogram power on TRAIN, local-refines +-0.25 at 0.05 step,
    * confirms ``sqrt(val-slice power) >= max(min_val_corr, 0.30)`` on the held-out stride slice - the 0.30 robust floor rejects finite-sample chance peaks (40-seed
      linear-fixture max spurious 0.232 vs genuine >= 0.96 at n=800); ``min_val_corr`` is the user-raisable lower bound,
    * DEFLATES both the train and val targets by least-squares-projecting out that frequency's ``[1, sin, cos]`` so the next iteration sees the remaining tones,

    stopping at ``max_freqs`` or the first frequency that fails the held-out gate. N-gated at ``n >= min_rows`` (default 800) so a small-n chance frequency never
    fires. Frequencies already in the running list (within a coarse-grid spacing) are skipped to avoid re-locking the same peak.

    GPU-RESIDENCY bench-note (iter17, 2026-06-23): this detector and its njit sub-kernels (_coarse_basis_njit, _corr_sq_reductions_njit,
    _power_centered_fused_par_njit) STAY CPU. F2 100k cProfile: _detect_fourier_freqs_for_col 0.357s tottime / 0.938s cum over 42 calls; _coarse_basis_njit
    0.201s/42; _power_centered_fused_par_njit 0.233s/924; _corr_sq_reductions_njit small - the whole family is ~3-4% of the 31.6s WALL. NOT resident-routable
    favourably on this HW for three independent reasons: (1) the detector caps + row-subsamples its working set at MLFRAME_FOURIER_DETECT_MAX_N (200k) and runs on a
    <=66k train slice, so the operand is small;
    (2) the body is a SEQUENTIAL deflation loop - pick peak -> _refine_peak_freq local scan -> held-out
    confirm -> least-squares deflate y_tr/y_va - with host-side argmax/corr control flow each iteration, so there is no single batched workload; (3) the only
    batchable piece (the coarse grid x n sin/cos plane build) was ALREADY tried in batched-matrix form TWICE and bench-rejected (np.outer + matrix sin/cos LOSES
    0.5-0.7x at n>=1100; raw-SS variant NEUTRAL) - the (<=48 x <=66k) transcendental plane's alloc + bandwidth dominates, and the GPU twin would re-pay that as
    H2D + a tiny launch 42*max_freqs times. _power_centered_fused_par_njit returns a single scalar per call (924 calls) - a GPU twin would transfer a 66k vector to
    compute ONE float, pure overhead. All three are already at the CPU optimum (fused njit(parallel) machine code, 2.45-9.2x over the numpy loop), gated below the
    parallel-crossover for small n.
    """
    _gpu_result = _try_gpu_fourier_detect(z01, y, f_grid, min_val_corr, min_rows, max_freqs)
    if _gpu_result is not None:
        return _gpu_result
    return _detect_fourier_freqs_host(z01, y, f_grid=f_grid, min_val_corr=min_val_corr, min_rows=min_rows, max_freqs=max_freqs)


def _detect_fourier_freqs_host(
    z01: np.ndarray,
    y: np.ndarray,
    *,
    f_grid: Sequence[float],
    min_val_corr: float,
    min_rows: int,
    max_freqs: int,
) -> list[float]:
    """The host body of :func:`_detect_fourier_freqs_for_col` (njit sub-kernels, no device attempt): the host side of the Fourier batch backend tuner."""
    z01 = np.asarray(z01, dtype=_crit_np_dtype()).ravel()
    y = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    n = z01.size
    if n != y.size or n < int(min_rows):
        return []
    if not np.all(np.isfinite(z01)) or not np.all(np.isfinite(y)):
        return []
    if float(np.std(z01)) < 1e-12 or float(np.std(y)) < 1e-12:
        return []
    grid = [float(f) for f in f_grid if float(f) > 0.0]
    if not grid:
        return []
    _split = _split_and_cap_fourier(z01, y, n)
    if _split is None:
        return []
    z_tr, z_va, y_tr, y_va = _split
    y_tr, y_va = _polynomial_detrend(z_tr, z_va, y_tr, y_va)
    if float(np.std(y_tr)) < 1e-9 or float(np.std(y_va)) < 1e-9:
        return []
    # Effective held-out floor. Even after the polynomial detrend, a FINITE-SAMPLE chance frequency can clear a lenient floor: across 40 linear-additive fixtures (``y
    # = sign(x1 + 0.7*x2)``, n=1200) the max spurious held-out sqrt-power was 0.232, while a genuine oscillation sits at >= 0.96 even at n=800 - a wide gap. A robust
    # 0.30 floor rejects the chance peaks without touching genuine recovery (gate-A multitone tones clear 0.6+). ``min_val_corr`` is honoured as a LOWER bound a
    # caller can RAISE; the built-in 0.30 is the anti-false-positive guard the small-n regime needs.
    _eff_min_val_corr = max(float(min_val_corr), 0.30)
    # Tail-aliasing guard (see _fourier_core_cycles): a frequency that completes < MIN_CORE_CYCLES over the inner-quantile core
    # is a sub-cycle ramp in the bulk whose oscillation lives only in the sparse tail -> not admitted. Span from the FULL axis.
    _core_span = core_span(z01)
    _coarse_basis = _build_coarse_basis(z_tr, grid)
    out: list[float] = []
    _greedy_fourier_frequency_search(max_freqs, y_tr, y_va, grid, _coarse_basis, z_tr, out, z_va, _core_span, _eff_min_val_corr)
    return out


# Auto-gate for the adaptive Fourier / chirp operators: a Fourier or chirp leg only helps where the RAW column is NOT already a strong smooth predictor of y. On a near-step / leak column (``leaky ~ y``) the cubic detrend leaves Gibbs ringing the periodogram mistakes for an oscillation; on a genuinely linear / monotone / heavy-tailed-monotone signal the raw column already carries the usability. In both cases a Fourier/chirp leg adds no generalisable signal - it only manufactures engineered columns that then evict the raw signal from ``support_``. So when the raw column's held-out cubic R^2 clears this cap, skip the adaptive operators for it; genuine oscillatory / chirp targets (raw cubic R^2 ~ 0) stay below the cap and keep firing.
_ADAPTIVE_FE_RAW_USABILITY_CAP: float = 0.5

# Cardinality ceiling for treating an integer-valued column as a categorical group key (NOT a continuous axis). A column whose distinct integer values number <=
# this is an arbitrary-label categorical - sin/cos of the label code is spurious periodicity (the "frequency" the adaptive detector finds is just fitting the
# arbitrary label->target mapping, not a real oscillation). Mirrors the int-as-cat group-key band used by the grouped-agg auto-detector + recommender (min 3);
# kept low (50) so an ordinal integer axis with many levels (counts, ages) still gets Fourier.
_FOURIER_INT_AS_CAT_MAX_CARD: int = 50


@numba.njit(cache=True, nogil=True)
def _is_int_as_cat_njit(x: np.ndarray, max_card: int) -> bool:
    """Fused int-as-cat test: ONE early-exiting pass replacing the numpy ``isfinite`` mask + full ``mod(.,1)==0`` pass + full ``np.unique`` sort.

    Walks ``x`` once: skips non-finite, returns False on the FIRST non-integer element (``v != floor(v)``), and tracks distinct finite values in a small
    linear-probe buffer that early-exits the moment cardinality exceeds ``max_card`` (so a high-card ordinal integer column - counts/ages - bails after seeing its
    51st distinct value instead of sorting all n rows). The boolean verdict is IDENTICAL to the numpy form (verified across low/high-card int, continuous, and
    NaN-mixed columns); ``np.unique``'s O(n log n) full sort over a 1M column was the dominant cost."""
    n = x.shape[0]
    # Intentional float64: table of distinct values indexed by the value keys, kept in double to match them
    uniq = np.empty(max_card + 1, dtype=np.float64)
    ucount = 0
    finite_count = 0
    for i in range(n):
        v = x[i]
        if not np.isfinite(v):
            continue
        finite_count += 1
        if v != np.floor(v):
            return False
        found = False
        for j in range(ucount):
            if uniq[j] == v:
                found = True
                break
        if not found:
            uniq[ucount] = v
            ucount += 1
            if ucount > max_card:
                return False
    if finite_count < 8:
        return False
    return 3 <= ucount <= max_card


@numba.njit(parallel=True, cache=True, nogil=True)
def _routable_columns_njit(M: np.ndarray, idx: np.ndarray, check_cat: bool, max_card: int, out: np.ndarray) -> None:  # pragma: no cover - njit
    """``out[t]``: column ``idx[t]`` of ``M`` is finite throughout and (with ``check_cat``) not an integer-coded group key (:func:`_is_int_as_cat_njit`), one column per thread."""
    for t in prange(idx.size):
        col = M[:, idx[t]]
        ok = True
        for i in range(col.shape[0]):
            if not np.isfinite(col[i]):
                ok = False
                break
        if ok and check_cat and _is_int_as_cat_njit(col, max_card):
            ok = False
        out[t] = ok


def _is_int_as_cat_axis(x: np.ndarray, *, max_card: int = _FOURIER_INT_AS_CAT_MAX_CARD) -> bool:
    """True iff ``x`` is an integer-valued low-cardinality column that reads as a categorical group key rather than a continuous
    axis. Fourier sin/cos of such a column's arbitrary integer labels is spurious (region code 0..9 has no periodicity), so the
    adaptive-Fourier basis must skip it - otherwise it floods the support with label-fitting sin/cos pairs that crowd out the
    genuinely useful grouped aggregates of that key. Continuous columns (floats, high-card ints) return False and keep Fourier.

    The finite/integer/cardinality checks are fused into ONE early-exiting njit pass (:func:`_is_int_as_cat_njit`) - bit-identical verdict, but a continuous column
    bails at the first fractional value and a high-card integer column bails at its ``max_card+1``-th distinct value, both without the full ``np.unique`` sort the
    numpy form paid on every 1M-row column."""
    x = np.ascontiguousarray(np.asarray(x, dtype=_crit_np_dtype()).ravel())
    return bool(_is_int_as_cat_njit(x, int(max_card)))


def _heldout_smooth_r2(x: np.ndarray, y: np.ndarray) -> float:
    """Held-out R^2 of y on a cubic in x ([1, x, x^2, x^3]); val = every 3rd row (the same stride the frequency detector uses). Scale/shift-invariant, so it reads identically on raw x or its normalised z. Returns 0.0 on degenerate input."""
    x = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    y = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    n = x.size
    if n != y.size or n < 32:
        return 0.0
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return 0.0
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    # SEEDED held-out split (P1-5): row-order-independent 1/3, robust to sorted/periodic input (see the detector above). Deterministic (seed 0).
    va = np.zeros(n, dtype=bool)
    va[np.random.default_rng(0).permutation(n)[: n // 3]] = True
    tr = ~va
    if int(tr.sum()) < 16 or int(va.sum()) < 8:
        return 0.0
    # Rank-normalise x to [-1, 1] so heavy tails (Cauchy / lognormal outliers) cannot dominate the least-squares fit and understate the raw column's usability. Ranks are a monotone reparametrisation, so a genuine oscillation stays non-cubic (gate keeps letting Fourier fire) while a monotone heavy-tailed signal reads as smooth (gate blocks Fourier on it).
    # single argsort + scatter (cProfile-driven: this rank computation was the dominant cost of
    # the whole function, 34ms/call @ n=99401) instead of a double argsort - same ranks (verified bit-
    # identical), ~1.7x faster (32.5ms -> 19.0ms @ n=99401): argsort once for the sort order, then scatter
    # 0..n-1 into that order's positions, instead of sorting the sort-order array a second time.
    from scipy.stats import rankdata

    ranks = (rankdata(x, method="average") - 1.0).astype(_crit_np_dtype(), copy=False)
    zx = (ranks / max(n - 1, 1)) * 2.0 - 1.0
    try:
        _Vtr = np.vander(zx[tr], 4)
        try:
            coef = np.linalg.solve(_Vtr.T @ _Vtr, _Vtr.T @ y[tr])  # normal-eq (lstsq fallback below)
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(_Vtr, y[tr], rcond=None)
    except Exception as e:
        log_throttle(logger, "_orth_extra_basis_fe._heldout_smooth_r2", logging.WARNING, "_heldout_smooth_r2: cubic Vandermonde fit failed, returning R2=0.0: %s", e)
        return 0.0
    pred = np.vander(zx[va], 4) @ coef
    yv = y[va]
    sse = float(np.sum((yv - pred) ** 2))
    sst = float(np.sum((yv - yv.mean()) ** 2))
    if sst < 1e-24:
        return 0.0
    return 1.0 - sse / sst


def _heldout_smooth_r2_prep(y: np.ndarray) -> Optional[tuple]:
    """Precompute the Y-ONLY, x-INDEPENDENT pieces of :func:`_heldout_smooth_r2`'s held-out cubic-fit gate - the train/val split mask, ``y[va]``/``y[tr]``, and the
    val-side total sum-of-squares ``sst`` - ONCE for a fixed ``y``, instead of every one of the (per-column) calls redoing them (cProfile, 2026-07-16 wellbore-100k
    fit: 4.6s / 50 calls in ``generate_extra_basis_features``'s adaptive-fire auto-gate loop, same ``y`` every call). The split itself is even seeded identically
    every call (``np.random.default_rng(0)``) so it was PROVABLY the same mask each time, not just coincidentally reproducible. Returns ``None`` on degenerate ``y``
    (caller then uses the exact original per-column function, which returns 0.0 the same way). Use with :func:`_heldout_smooth_r2_fast`."""
    y = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    n = y.size
    if n < 32 or not np.all(np.isfinite(y)) or float(np.std(y)) < 1e-12:
        return None
    va = np.zeros(n, dtype=bool)
    va[np.random.default_rng(0).permutation(n)[: n // 3]] = True
    tr = ~va
    if int(tr.sum()) < 16 or int(va.sum()) < 8:
        return None
    yv = y[va]
    sst = float(np.sum((yv - yv.mean()) ** 2))
    if sst < 1e-24:
        return None
    return va, tr, y[tr], yv, sst


@numba.njit(cache=True, nogil=True)
def _cubic_normal_system(ranks: np.ndarray, va: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """The augmented ``(4, 5)`` normal system of the cubic ``[z^3, z^2, z, 1]`` on the training rows (``va`` False), ``z = 2 * (rank - 1) / (n - 1) - 1``, from power sums in one pass."""
    n = ranks.shape[0]
    denom = max(n - 1, 1)
    pw = np.zeros(7)
    rhs = np.zeros(4)
    t = 0
    for i in range(n):
        if va[i]:
            continue
        z = (ranks[i] - 1.0) / denom * 2.0 - 1.0
        yy = y_tr[t]
        t += 1
        p = 1.0
        for k in range(7):
            pw[k] += p
            if k < 4:
                rhs[3 - k] += yy * p
            p *= z
    a = np.empty((4, 5))
    for r in range(4):
        for c in range(4):
            a[r, c] = pw[6 - r - c]  # column order [z^3, z^2, z, 1]: entry (r, c) is the sum of z^((3 - r) + (3 - c))
        a[r, 4] = rhs[r]
    return a


@numba.njit(cache=True, nogil=True)
def _solve_augmented4(a: np.ndarray) -> np.ndarray:
    """Solution of the augmented ``(4, 5)`` system by pivoted elimination; four NaN when it is singular (the caller then takes the least-squares form)."""
    coef = np.full(4, np.nan)
    for col in range(4):
        piv = col
        for r in range(col + 1, 4):
            if abs(a[r, col]) > abs(a[piv, col]):
                piv = r
        if abs(a[piv, col]) < 1e-300:
            return coef
        if piv != col:
            for c in range(5):
                tmp = a[col, c]
                a[col, c] = a[piv, c]
                a[piv, c] = tmp
        for r in range(col + 1, 4):
            f = a[r, col] / a[col, col]
            for c in range(col, 5):
                a[r, c] -= f * a[col, c]
    for r in range(3, -1, -1):
        acc = a[r, 4]
        for c in range(r + 1, 4):
            acc -= a[r, c] * coef[c]
        coef[r] = acc / a[r, r]
    return coef


@numba.njit(cache=True, nogil=True)
def _cubic_heldout_r2_kernel(ranks: np.ndarray, va: np.ndarray, y_tr: np.ndarray, yv: np.ndarray, sst: float) -> float:
    """Held-out R^2 of the cubic fit of ``y`` on ``z = 2 * (rank - 1) / (n - 1) - 1`` (``ranks`` are the 1-based average ranks): the normal equations on the training rows, their pivoted
    solution and the squared error on the validation rows (``va`` True), in double precision. ``NaN`` when the system is singular, so the caller takes the numpy form (``np.linalg.lstsq``).
    """
    coef = _solve_augmented4(_cubic_normal_system(ranks, va, y_tr))
    if coef[0] != coef[0]:
        return np.nan
    n = ranks.shape[0]
    denom = max(n - 1, 1)
    sse = 0.0
    v = 0
    for i in range(n):
        if va[i]:
            z = (ranks[i] - 1.0) / denom * 2.0 - 1.0
            d = yv[v] - (((coef[0] * z + coef[1]) * z + coef[2]) * z + coef[3])
            sse += d * d
            v += 1
    return 1.0 - sse / sst


def _heldout_smooth_r2_fast(x: np.ndarray, prep: tuple) -> float:
    """Fast twin of :func:`_heldout_smooth_r2` given a precomputed ``prep`` from
    :func:`_heldout_smooth_r2_prep` (the SAME fixed ``y`` across many columns' ``x``) - only the
    x-dependent rank-normalise + cubic Vandermonde fit/predict re-runs per call. Bit-identical to the
    original (verified: same split mask, same y-side sums, same formula, just hoisted out of the loop)."""
    va, tr, y_tr, yv, sst = prep
    x = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    if x.size != va.size or not np.all(np.isfinite(x)) or fe_std_below(x):
        return 0.0
    # average ranks (0-based): tied feature values share one rank instead of being ordered by row position
    # (the compiled radix-order ranks: the average rank of a tie run is the same number whichever sort finds the run; scipy's ``rankdata`` took 12 ms per column at 30000 rows)
    from .._mrmr_fit_impl._eng_dedup_batch_corr import _avg_ranks_inplace

    n = x.size
    ranks64 = np.empty(n, dtype=np.float64)  # Intentional float64: average ranks are halves of integers, exact in double as scipy returns them
    _avg_ranks_inplace(np.ascontiguousarray(x), n, np.empty(n, dtype=np.int64), ranks64)
    r2 = float(_cubic_heldout_r2_kernel(ranks64, np.ascontiguousarray(va), np.ascontiguousarray(y_tr, dtype=np.float64), np.ascontiguousarray(yv, dtype=np.float64), float(sst)))  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
    if r2 == r2:  # a singular normal system returns NaN: the least-squares form below decides it
        return r2
    ranks = (ranks64 - 1.0).astype(_crit_np_dtype(), copy=False)
    zx = (ranks / max(n - 1, 1)) * 2.0 - 1.0
    try:
        _Vtr = np.vander(zx[tr], 4)
        try:
            coef = np.linalg.solve(_Vtr.T @ _Vtr, _Vtr.T @ y_tr)
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(_Vtr, y_tr, rcond=None)
    except Exception as e:
        log_throttle(logger, "_orth_extra_basis_fe._heldout_smooth_r2_fast", logging.WARNING, "_heldout_smooth_r2_fast: cubic Vandermonde fit failed, returning R2=0.0: %s", e)
        return 0.0
    pred = np.vander(zx[va], 4) @ coef
    sse = float(np.sum((yv - pred) ** 2))
    return float(1.0 - sse / sst)


# generate/recipe entry points carved to _orth_extra_basis_fe_generate.py (1k-LOC ceiling), re-exported
# here for backward-compat callers importing them from this module.
#
# This used to be a plain top-level `from ._orth_extra_basis_fe_generate import ...`, but that sibling module ITSELF imports 9 names back from THIS module at ITS
# OWN top level - a genuine circular top-level import that only resolved because every current caller happens to trigger it via this module first (so by the time
# this line executes, this module's names are already bound). Any future caller importing `_orth_extra_basis_fe_generate` FIRST would hit `ImportError: cannot
# import name ... from partially initialized module`. A lazy module __getattr__ (PEP 562) defers the import to first actual attribute access, breaking the
# load-order dependency entirely.
#
# ``_detect_fourier_freq_for_col`` (singular) moved to the same sibling to keep this module under the 1k LOC ceiling; it needs no forward-declared name here since
# it was never defined in this module's own namespace by callers importing it directly (only via this lazy dispatch).
_LAZY_GENERATE_NAMES = (
    "_build_recipe_from_meta",
    "generate_extra_basis_features",
    "hybrid_orth_extra_basis_fe_with_recipes",
    "_detect_fourier_freq_for_col",
)


def __getattr__(name: str):
    if name in _LAZY_GENERATE_NAMES:
        from . import _orth_extra_basis_fe_generate as _gen

        return getattr(_gen, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
