"""Conditional-permutation / analytic chi-square CMI null for the FE redundancy gate.

Carved from _fe_cmi_redundancy_gate.py: the significance-floor + debias null computation
(``_conditional_perm_null``) plus the analytic-null size threshold. The gate facade re-imports
every name; all heavy MI/GPU primitives are lazy-imported inside the function so import stays cheap."""

from __future__ import annotations

import logging
import os as _os
import threading
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from mlframe.feature_selection.filters._lazy_host_codes import size_of
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # noqa: F401  (thrust aborts the process on a short pool)

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

# Conditional-permutation floor: within-stratum shuffles + the null-quantile used as the significance bar.
_CMI_FLOOR_PERMUTATIONS = 25
_CMI_FLOOR_QUANTILE = 0.95

# Minimum n at which the analytic chi-square CMI null replaces the within-stratum permutation null.
# Env-tunable via MLFRAME_CMI_ANALYTIC_NULL_MIN_N.
_CMI_ANALYTIC_NULL_MIN_N_DEFAULT = 20_000


def _cmi_analytic_null_min_n() -> int:
    """Minimum ``n`` at which the analytic chi-square CMI null replaces the within-stratum permutation null, from ``MLFRAME_CMI_ANALYTIC_NULL_MIN_N`` or the module default."""
    raw = _os.environ.get("MLFRAME_CMI_ANALYTIC_NULL_MIN_N", "").strip()
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return v
        except ValueError:
            pass
    return _CMI_ANALYTIC_NULL_MIN_N_DEFAULT


class _NullInputs:
    """The candidate / target codes and the RNG one perm-null call works on, with the host copy of the candidate derived lazily.

    ``cand_bin`` may be an ALREADY-RESIDENT cupy int64 code (device-born binning) OR a host int64 array. The resident handle ``cand_dev`` is kept
    so the GPU-resident perm-null branches consume it WITHOUT a re-upload (``conditional_perm_null_gpu`` has an ``isinstance(x, cp.ndarray)``
    resident-input branch); the host ``x`` is derived LAZILY (one D2H) only when a genuine host path is reached (the analytic marginal-seed
    renumber, or the batched / CPU permutation fallbacks). On the dominant large-n analytic conditional path with ``precomp_cards`` supplied,
    ``x`` is never materialised at all.
    """

    def __init__(self, cand_bin: Any, y_bin: np.ndarray, seed: int, salt: int) -> None:
        self.cand_bin = cand_bin
        self.cand_dev = _conditional_perm_n_precomp_cards_supplied_never(cand_bin, None)
        self.y = np.ascontiguousarray(y_bin, dtype=np.int64).ravel()
        self.n_size = int(self.cand_dev.size) if self.cand_dev is not None else int(size_of(cand_bin))
        self.seed = seed
        self.salt = salt
        self._host: Optional[np.ndarray] = None
        self._rng: Any = None

    @property
    def rng(self) -> Any:
        """The per-candidate generator (``SeedSequence([seed, salt])``), created on first use so the analytic path never builds it."""
        if self._rng is None:
            self._rng = np.random.default_rng(np.random.SeedSequence([int(self.seed) & 0xFFFFFFFF, int(self.salt) & 0xFFFFFFFF]))
        return self._rng

    def host_x(self) -> np.ndarray:
        """The candidate codes as a host int64 array, D2H-transferring once and caching the result."""
        # D2H the resident code once (cached) or contiguous-cast a host input.
        if self._host is None:
            if self.cand_dev is not None:
                import cupy as _cp2

                self._host = np.ascontiguousarray(_cp2.asnumpy(self.cand_dev), dtype=np.int64).ravel()
            else:
                self._host = np.ascontiguousarray(self.cand_bin, dtype=np.int64).ravel()
        return self._host

    def resident_or_host(self) -> Any:
        """The resident candidate when there is one, else the host copy (what ``conditional_perm_null_gpu`` takes)."""
        return self.cand_dev if self.cand_dev is not None else self.host_x()


def _analytic_cmi_null(
    inp: _NullInputs, z_support: Optional[np.ndarray], z_support_dev: Any, precomp_cards: Optional[tuple], quantile: float
) -> Optional[tuple[float, float]]:
    """ANALYTIC CMI NULL: ``(floor, null_mean)`` from the chi-square law, or ``None`` when it does not apply (small n, sparse cells, no scipy, an error).

    The 25 within-stratum permutations exist only to estimate
    the null distribution of the plug-in CMI under conditional independence X _||_ Y | Z. That
    null has a known asymptotic form: the likelihood-ratio (G) statistic ``2N * CMI`` is
    chi-square with df = ``sum_z (Bx_z - 1)(By_z - 1)``, summed over the conditioning strata.
    Using OCCUPIED-cell counts this df equals exactly ``k_xyz + k_z - k_xz - k_yz`` - the SAME
    quantity the Miller-Madow bias term in ``_cmi_from_binned`` already computes (the plug-in CMI
    bias is ``-df/(2N)``). So the null is distributed as ``chi2(df)/(2N)``:
      * null_mean = E[chi2(df)/(2N)] = df/(2N)  - IDENTICAL to what the permutation mean estimates
        (the candidate's finite-sample bias), so the debiased excess ``cmi - null_mean`` (leg 2) is
        selection-EQUIVALENT to the permutation path by construction (matched bias estimator).
      * floor    = chi2.ppf(quantile, df)/(2N)  - the analytic ``quantile`` of the same null, the
        significance bar (leg 1), replacing the empirical 95th percentile of 25 draws.
    Bias-consistent with the observed CMI's Miller-Madow correction and free of the 25-permutation
    cost (the single largest steady-state redundancy-gate hotspot at large n). Gated on the same
    safe-conditions as the pair-path analytic MI null: n >= the analytic-null threshold AND the
    contingency cells are not sparse (avg expected count >= the min-cell floor). Below either, or
    when scipy.chi2 is unavailable, falls back to the exact permutation null. Env off-switch:
    MLFRAME_MI_ANALYTIC_NULL=0 routes everything to the permutation path.
    """
    from ._mi_greedy_cmi_fe import _entropy_from_classes, _renumber_joint

    try:
        from ._analytic_mi_null import _HAVE_CHI2, _chi2, _min_expected_cell, analytic_null_enabled
    except ImportError as e:
        logger.debug("_analytic_mi_null import failed, analytic null unavailable: %s", e)
        return None
    if not (_HAVE_CHI2 and analytic_null_enabled() and inp.n_size >= _cmi_analytic_null_min_n()):
        return None
    try:
        _n = float(max(1, inp.n_size))
        if (z_support is None or z_support.size == 0) and z_support_dev is None:
            if inp.cand_dev is not None:
                import cupy as _cp_k

                k_x = int(_cp_k.unique(inp.cand_dev).size)  # occupied classes counted on the card: one scalar crosses instead of the whole code column
            else:
                _, k_x = _entropy_from_classes(inp.host_x())
            _, k_y = _entropy_from_classes(inp.y)
            _df = (int(k_x) - 1) * (int(k_y) - 1)
            _cells = max(1, int(k_x) * int(k_y))
        else:
            # z_support may be host OR None with a resident z_support_dev (device-born support). Keep _z host
            # only if a host consumer is actually reached (the no-precomp-cards renumber fallback below);
            # the precomp_cards + resident joint_cardinalities paths need no host z (no D2H).
            _z = np.ascontiguousarray(z_support, dtype=np.int64).ravel() if z_support is not None else None
            # GPU route: the analytic-null df needs only the OCCUPIED-cell counts
            # (k_z/k_xz/k_yz/k_xyz) -> device cp.unique(...).size replaces the host renumber+entropy.
            # Label-invariant -> same df. Gated (STRICT / MLFRAME_CMI_GPU), falls back to CPU on error.
            _ks = _conditional_perm_n_label_invariant_same_df(precomp_cards, inp.n_size, inp.cand_dev, inp.host_x, inp.y, _z, z_support_dev, None)
            if _ks is not None:
                k_z, k_xz, k_yz, k_xyz = _ks
            else:
                # Host renumber fallback (no precomp_cards + no resident cards): materialise the support on
                # host from the device-born copy (rare - a single D2H only when both device card paths miss).
                if _z is None and z_support_dev is not None:
                    import cupy as _cp

                    _z = np.ascontiguousarray(_cp.asnumpy(z_support_dev), dtype=np.int64).ravel()
                assert _z is not None  # the enclosing else-branch condition guarantees z_support or z_support_dev is present
                _xh = inp.host_x()
                _, k_xz = _renumber_joint(_xh, _z)
                _, k_yz = _renumber_joint(inp.y, _z)
                _, k_xyz = _renumber_joint(_xh, inp.y, _z)
                _, k_z = _entropy_from_classes(_z)
            # df = sum_z (Bx_z - 1)(By_z - 1) over OCCUPIED strata = k_xyz - k_xz - k_yz + k_z
            # (occupied-cell expansion). This is EXACTLY the Miller-Madow CMI bias numerator
            # ``_cmi_from_binned`` uses (``cmi_bias = (k_xyz + k_z - k_xz - k_yz)/(2n)``), so
            # ``null_mean = df/(2N)`` matches the plug-in CMI's bias term sign-for-sign and is
            # always >= 0 for nested supports. (Prior form ``k_xz+k_yz-k_z-k_xyz`` was the NEGATED
            # quantity -> df<0 for every sparse high-cardinality joint, so the >0 guard below sent
            # ALL conditional calls to the permutation null and the analytic path never engaged.)
            _df = int(k_xyz) + int(k_z) - int(k_xz) - int(k_yz)
            _cells = max(1, int(k_xyz))
        # Sparse-cell safe-condition (chi-square "expected >= 5" rule): avg expected count over
        # the joint cells must clear the floor, else the asymptotic is unreliable -> permute.
        if _df > 0 and (_n / float(_cells)) >= _min_expected_cell():
            _null_mean = _df / (2.0 * _n)
            _floor = float(_chi2.ppf(float(quantile), _df)) / (2.0 * _n)
            if _floor < 0.0:
                _floor = 0.0
            return float(_floor), float(_null_mean)
        # else: fall through to the permutation null (sparse cells / degenerate df).
    except Exception as exc:
        log_throttle(logger, "cmi_null.analytic", logging.WARNING, "analytic CMI null failed (%s: %s); the permutation null runs", type(exc).__name__, exc)
    return None


def _gpu_resident_flag() -> bool:
    """Whether the GPU-resident perm-null is on (``perm_null_gpu_resident_enabled``); a failing check counts as off."""
    try:
        from ._fe_cmi_perm_null_gpu import perm_null_gpu_resident_enabled

        return bool(perm_null_gpu_resident_enabled())
    except Exception as e:
        # fallback: a failing flag check keeps the GPU-resident perm-null off, the host path that always works.
        logger.debug("perm_null_gpu_resident_enabled() check failed, defaulting to non-resident: %s", e)
        return False


def _resident_support_null(inp: _NullInputs, z_support_dev: Any, n_permutations: int, quantile: float, seed: int, salt: int) -> Optional[tuple[float, float]]:
    """RESIDENT-SUPPORT conditional perm-null: a device-born z_support is available -> run the GPU-resident conditional null with order/z_rank
    DERIVED ON DEVICE from the resident z (conditional_perm_null_gpu), so the support / order / z_rank / candidate never cross H2D.

    Only on a cupy fault (or when the resident path is off) does it return ``None`` so the caller falls through to the host order/z_rank path
    (which materialises z from the device copy). Selection-equivalent (this GPU null already uses a device-RNG shuffle; the device stratum
    grouping is another valid grouping).
    """
    from ._mi_greedy_cmi_fe import _cmi_gpu_enabled

    if not (_cmi_gpu_enabled(n=inp.n_size, p=int(n_permutations), min_p=2) and int(n_permutations) > 1):
        return None
    try:
        from ._fe_cmi_perm_null_gpu import perm_null_gpu_resident_enabled, conditional_perm_null_gpu

        if perm_null_gpu_resident_enabled():
            return conditional_perm_null_gpu(
                inp.resident_or_host(),
                inp.y,
                z_support_dev,
                order=None,
                z_rank=None,
                n_permutations=int(n_permutations),
                quantile=quantile,
                seed=seed,
                salt=salt,
                codes_trusted=True,
            )
    except Exception as exc:
        log_throttle(logger, "cmi_null.resident_support", logging.WARNING, "resident-support GPU conditional perm-null failed (%s: %s); the host order/z_rank path runs", type(exc).__name__, exc)
    return None


def _marginal_perm_null(inp: _NullInputs, n_permutations: int, quantile: float, seed: int, salt: int) -> tuple[float, float]:
    """Marginal-permutation null (seed step): free shuffle of the candidate -> null MARGINAL MI(cand; y).

    Mean estimates the marginal MI bias at this n; the seed's debiased excess = max(0, marginal_mi - this mean).
    """
    from ._mi_greedy_cmi_fe import _cmi_gpu_enabled, marginal_mi_binned_fixed_y, precompute_marginal_y_terms

    nperm = int(n_permutations)
    # GPU-RESIDENT marginal null (default OFF -> MLFRAME_FE_CMI_PERM_NULL_GPU, requires the RESIDENT path).
    # Draws the shuffle KEYS on device (cupy RandomState, no per-perm key H2D) and reduces the floor/mean on
    # device; only the two scalars return. Selection-EQUIVALENT (device RNG stream != numpy's; same
    # (seed,salt)). BENCH-REJECTED on the 6-SM GTX 1050 Ti (regressed wall; see _fe_cmi_perm_null_gpu module
    # docstring) -> behind its own sub-flag so plain RESIDENT keeps the faster host-key path below. Falls back
    # to the host-key batched path then the CPU loop on any cupy error. Plain STRICT stays byte-identical.
    if _gpu_resident_flag() and _cmi_gpu_enabled(n=inp.n_size, p=nperm, min_p=2) and nperm > 1:
        try:
            from ._fe_cmi_perm_null_gpu import conditional_perm_null_gpu

            # Pass the RESIDENT candidate code directly (conditional_perm_null_gpu resident-input branch) so
            # the marginal seed null never re-uploads the candidate; host code otherwise.
            return conditional_perm_null_gpu(
                inp.resident_or_host(),
                inp.y,
                None,
                order=None,
                z_rank=None,
                n_permutations=nperm,
                quantile=quantile,
                seed=seed,
                salt=salt,
                codes_trusted=True,
            )
        except Exception as exc:
            log_throttle(logger, "cmi_null.marginal_gpu", logging.WARNING, "GPU-resident marginal perm-null failed (%s: %s); the host path runs", type(exc).__name__, exc)
    # BATCHED marginal null under STRICT (default OFF -> CPU loop): all nperm free-shuffled columns
    # into one (n, nperm) matrix (SAME rng draws) -> one batched_cmi_gpu(..., z=None) call.
    xh = inp.host_x()
    if _cmi_gpu_enabled(n=inp.n_size, p=nperm, min_p=2) and nperm > 1:
        try:
            import cupy as cp
            from ._fe_batched_mi import batched_cmi_gpu
            from ._fe_cmi_perm_null_gpu import _floor_mean_from_nulls_dev

            Xp = np.empty((xh.size, nperm), dtype=np.int64)
            for i in range(nperm):
                Xp[:, i] = xh[inp.rng.permutation(xh.size)]
            # null CMI vector reduced on-device -> stays resident, one D2H for (floor, mean)
            nulls_dev = batched_cmi_gpu(Xp, inp.y, None, return_device=True)
            return _floor_mean_from_nulls_dev(cp, nulls_dev, quantile)
        except Exception as e:  # non-fatal by design: the host loop below gives the same null
            log_throttle(logger, "cmi_null.marginal_batched", logging.WARNING, "batched device marginal perm-null failed (%s: %s); the host loop runs", type(e).__name__, e)
    # y is FIXED across all marginal shuffles, so H(Y) and its occupied-cell count k_y are
    # invariant - hoist the y-only block ONCE (precompute_marginal_y_terms) and reuse it per
    # perm via marginal_mi_binned_fixed_y, instead of re-binning y + recomputing H(Y) inside
    # every _cmi_from_binned(x_perm, y, None) call. Bit-identical (same plug-in entropies +
    # Miller-Madow bias, only the redundant per-perm H(Y) recompute + y int64 cast removed).
    y_i_m, h_y_m, k_y_m = precompute_marginal_y_terms(inp.y)
    # Intentional float64: permutation-null accumulator compared against the f64 observed CMI.
    nulls = np.empty(nperm, dtype=np.float64)
    for i in range(nperm):
        x_perm = xh[inp.rng.permutation(xh.size)]
        nulls[i] = float(marginal_mi_binned_fixed_y(x_perm, y_i_m, h_y_m, k_y_m))
    return float(np.quantile(nulls, quantile)), float(np.mean(nulls))


_SUPPORT_CACHE: "list[tuple[np.ndarray, np.ndarray, _StratifiedSupport]]" = []  # [(y copy, z copy, support)], newest last
_SUPPORT_CACHE_MAX = 2
_SUPPORT_CACHE_LOCK = threading.Lock()


def _stratified_support_cached(inp: "_NullInputs", z: np.ndarray) -> "_StratifiedSupport":
    """``_StratifiedSupport(inp, z)``, built once per (target, support) content.

    The support holds only what ``y`` and ``z`` fix (the stratum order and ranks, the hoisted H(Y,Z) / H(Z) terms), none of it depends on the candidate or on the random
    stream, and a gate round or a block of pairs scores many candidates against the same support (10 to 35 ms of host work per build at 100000 rows, as much as the device null).
    A hit needs equal shapes and equal contents, so an array changed in place cannot return a stale support."""
    y = np.asarray(inp.y)
    with _SUPPORT_CACHE_LOCK:
        for yc, zc, sup in _SUPPORT_CACHE:
            if yc.shape == y.shape and zc.shape == z.shape and np.array_equal(zc, z) and np.array_equal(yc, y):
                return sup
    sup = _StratifiedSupport(inp, z)
    with _SUPPORT_CACHE_LOCK:
        _SUPPORT_CACHE.append((y.copy(), z.copy(), sup))
        del _SUPPORT_CACHE[:-_SUPPORT_CACHE_MAX]
    return sup


class _StratifiedSupport:
    """The conditioning support grouped into strata, with the shuffle-invariant pieces of the conditional CMI hoisted out of the permutation loop."""

    def __init__(self, inp: _NullInputs, z: np.ndarray) -> None:
        from ._mi_greedy_cmi_fe import precompute_cmi_yz_terms

        self.z = z
        # Group row indices by support stratum once; permute the CANDIDATE column
        # within each stratum (preserves the ``cand | support`` distribution - the
        # conditional permutation null of Berrett et al. 2020).
        self.order = np.argsort(z, kind="stable")
        self.sorted_z = z[self.order]
        boundaries = np.flatnonzero(np.diff(self.sorted_z)) + 1
        self.has_groups = any(g.size > 1 for g in np.split(self.order, boundaries))
        if not self.has_groups:
            return
        # y and z are fixed across permutations (only x is reshuffled within strata),
        # so the H(Y,Z) / H(Z) block of the conditional CMI is invariant - hoist it
        # out of the loop and recompute only the x-dependent xz / xyz terms per perm.
        self.y_i, self.z_i, self.h_yz, self.h_z, self.k_yz, self.k_z, self.n_f = precompute_cmi_yz_terms(inp.y, z)
        # VECTORISED within-stratum permutation (perf). The previous per-stratum Python loop
        # ``for g in groups: x_perm[g] = x[g[rng.permutation(g.size)]]`` issued ONE rng.permutation PER
        # stratum PER perm; at n=100k with a high-cardinality conditioning support that is hundreds of
        # thousands of calls - measured 697k calls / 14.4s, the single largest steady-state FE hotspot.
        # A uniform within-group shuffle is a single lexsort: draw one random key per row and sort by
        # (stratum, key); since ``sorted_z`` is already sorted, each contiguous stratum block is reordered
        # by its keys alone -> an independent uniform permutation within every stratum in one vectorised
        # pass (size-1 strata are fixed points, exactly as the old ``g.size > 1`` guard left them). This is
        # the SAME conditional permutation null (Berrett et al. 2020) - only the RNG draw sequence changes,
        # so the floor/mean are unchanged in expectation (verified: identical feature selection on the
        # canonical recovery fit). ``order``/``sorted_z`` were computed once above.
        # ``x_sorted`` (x reordered into contiguous stratum blocks) is only consumed by the HOST fallbacks below
        # (the batched-device build and the per-perm CPU loop); the DEFAULT-ON GPU-resident branch does the reorder
        # on device from the resident ``cand_dev``. Defer it (via ``host_x()``) so the resident path never D2Hs the
        # candidate just to build a host reorder it will not use.
        # SINGLE-KEY argsort within-stratum shuffle (perf). The per-perm
        # ``np.lexsort((keys, sorted_z))`` runs TWO stable radix passes (one per key) over all n
        # rows every permutation - and at a high-cardinality conditioning support (thousands of
        # strata) it was the DOMINANT cost of the conditional null, above the CMI eval itself
        # (measured: 25-perm loop 224ms -> 75ms, 3.0x, at n=30k / 1500 strata). Since ``sorted_z``
        # is already grouped, replace it with a DENSE STRATUM RANK (0,1,2,... over the sorted
        # blocks) and a SINGLE ``argsort(z_rank + keys)``: ``keys`` lie in [0,1) and ``z_rank`` is
        # integer, so ``z_rank + keys`` stays in the half-open band ``[rank, rank+1)`` per stratum
        # - blocks never overlap, so the argsort orders strictly by stratum then by key within
        # each block. This is the SAME within-stratum uniform permutation lexsort produced: for an
        # identical ``keys`` draw the resulting order is bit-identical (verified: ``sorted_z`` after
        # both reorderings is equal element-for-element), so the RNG draw sequence and every null
        # value are unchanged - selection is bit-identical, not merely equivalent.
        self.z_rank = np.zeros(inp.n_size, dtype=np.float64)  # Intentional float64: stratum ranks are integers that float32 stops representing past 2**24
        if inp.n_size > 1:
            self.z_rank[1:] = np.cumsum(self.sorted_z[1:] != self.sorted_z[:-1])


def _conditional_gpu_resident_null(
    inp: _NullInputs, sup: _StratifiedSupport, nperm: int, quantile: float, seed: int, salt: int
) -> Optional[tuple[float, float]]:
    """GPU-RESIDENT conditional null (DEFAULT ON under the RESIDENT path -> opt-out MLFRAME_FE_CMI_PERM_NULL_GPU=0).

    Holds the candidate / target / support codes resident on device, draws the within-stratum shuffle KEYS on
    device (cupy RandomState - no per-perm key H2D), builds all nperm shuffled columns and scores CMI on the
    device (VRAM-chunked over perms so the dense (chunk, Kx*Kyz) joint always fits a small card - at the full-n
    gate calls the support is near-continuous, Kz ~ 1e5, so the whole-batch joint is multi-GB), reducing the
    floor/mean on device; only the two scalars return. Selection-EQUIVALENT (the device RNG stream differs from
    numpy's, but the same (seed,salt) makes it reproducible and the quantile / mean over the draws agree within
    the gate's razor tolerance -> identical F2 selection, verified). The earlier +8s "bench-rejection" was a
    contention artifact (the A/B ran on a GPU shared with another job; see the corrected _fe_cmi_perm_null_gpu
    module bench note). H2D audit of a 1M strict-resident fit: enabling this for ALL gate calls (the VRAM-chunk
    removed the OOM that used to force the fallback) dropped total bulk H2D from 3528 to 1832 MB by killing the
    800 MB host-key keys + the per-perm candidate re-uploads. Falls back to the host-key batched path, then the
    exact per-perm CPU loop, only on a genuine cupy error (``None`` here). Plain STRICT (RESIDENT off) is
    byte-identical - this branch is skipped entirely.
    """
    from ._mi_greedy_cmi_fe import _cmi_gpu_enabled

    if not (_gpu_resident_flag() and _cmi_gpu_enabled(n=inp.n_size, p=nperm, min_p=2) and nperm > 1):
        return None
    try:
        from ._fe_cmi_perm_null_gpu import conditional_perm_null_gpu

        # Pass the RESIDENT candidate code directly (conditional_perm_null_gpu resident-input branch reorders
        # ``dx[order]`` on device), so the candidate never re-crosses H2D at the ``permnull_cand_x`` site;
        # host code otherwise.
        return conditional_perm_null_gpu(
            inp.resident_or_host(),
            sup.y_i,
            sup.z_i,
            order=sup.order,
            z_rank=sup.z_rank,
            n_permutations=nperm,
            quantile=quantile,
            seed=seed,
            salt=salt,
            codes_trusted=True,
        )
    except Exception as exc:
        log_throttle(logger, "cmi_null.conditional_gpu", logging.WARNING, "GPU-resident conditional perm-null failed (%s: %s); the host path runs", type(exc).__name__, exc)
    return None


def _conditional_batched_gpu_null(inp: _NullInputs, sup: _StratifiedSupport, nperm: int, quantile: float) -> Optional[tuple[float, float]]:
    """BATCHED born-on-device null under STRICT (default OFF -> per-perm CPU loop). ``None`` when it is off or a cupy call fails.

    y_i/z_i are shuffle-invariant; only the within-stratum-shuffled candidate varies per perm -> build all nperm
    shuffled columns into one (n, nperm) matrix (SAME rng draws as the loop) and score CMI(x_perm; y|z)
    for every perm in ONE batched_cmi_gpu workload, replacing nperm per-call cp.unique CMIs.
    """
    from ._mi_greedy_cmi_fe import _cmi_gpu_enabled

    if not (_cmi_gpu_enabled(n=inp.n_size, p=nperm, min_p=2) and nperm > 1):
        return None
    try:
        from ._fe_batched_mi import batched_cmi_gpu
        import cupy as cp

        # DEVICE within-stratum shuffle. The host built the nperm shuffled candidate
        # columns with a per-perm np.argsort (the dominant steady-state host cost on sparse conditional
        # joints, where the analytic null falls back to permutations). Move only the ARGSORT + gather +
        # CMI to the GPU while keeping the RNG KEY DRAW on the host (np ``rng.random``, cheap) so the
        # permutations are BIT-IDENTICAL to the per-perm CPU loop below: ``z_rank+keys`` has distinct
        # values per row (keys are distinct floats), so argsort has no ties and cp.argsort matches
        # np.argsort(kind="stable") element-for-element -> identical Xp -> identical nulls -> identical
        # floor/null-mean -> bit-identical selection (NOT merely statistically equivalent). One batched
        # (n,nperm) device argsort replaces nperm host argsorts; codes stay resident for the CMI.
        x_sorted = inp.host_x()[sup.order]
        # Intentional float64: sort keys for the (n, nperm) device argsort; f64 keeps tie order identical to the host path.
        keys = np.empty((inp.n_size, nperm), dtype=np.float64)
        for i in range(nperm):
            keys[:, i] = inp.rng.random(inp.n_size)  # per-perm draw -> SAME sequence as the CPU loop
        # Admission before the (n, nperm) keys, orders and shuffled candidates: a refusal returns None, the per-permutation CPU loop the caller runs.
        from ._fe_gpu_vram import fe_gpu_has_vram_cushion

        if not fe_gpu_has_vram_cushion(3 * int(inp.n_size) * int(nperm) * 8):
            log_throttle(logger, "cmi_null.batched_vram", logging.WARNING, "batched device conditional null refused by the VRAM cushion (n=%d, nperm=%d); the host loop runs", inp.n_size, nperm)
            return None
        z_rank_d = cp.asarray(sup.z_rank)[:, None]
        within = device_argsort(z_rank_d + cp.asarray(keys), axis=0)  # (n, nperm) within-stratum orders
        x_sorted_d = cp.asarray(x_sorted)
        order_d = cp.asarray(sup.order)
        Xp_d = cp.empty((inp.n_size, nperm), dtype=cp.int64)
        Xp_d[order_d, :] = x_sorted_d[within]  # xp[order] = x_sorted[within], per perm
        from ._fe_cmi_perm_null_gpu import _floor_mean_from_nulls_dev

        nulls_dev = batched_cmi_gpu(Xp_d, sup.y_i, sup.z_i, return_device=True)  # stays resident
        return _floor_mean_from_nulls_dev(cp, nulls_dev, quantile)
    except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
        log_throttle(logger, "cmi_null.batched_gpu", logging.WARNING, "batched device conditional null failed (%s: %s); the exact per-permutation host loop runs", type(e).__name__, e)
    return None


#: Largest ``strata x x levels x y levels`` table the contingency-table null keeps per thread (int64 cells); a near-continuous support goes through the shuffle loop.
_TABLE_NULL_MAX_CELLS = 4_000_000


def _table_null_enabled() -> bool:
    """The contingency-table null of the host path (``MLFRAME_CMI_NULL_SHUFFLE=1`` keeps the row-shuffle loop)."""
    return _os.environ.get("MLFRAME_CMI_NULL_SHUFFLE", "").strip() != "1"


def _conditional_table_null(inp: _NullInputs, sup: _StratifiedSupport, nperm: int, quantile: float) -> Optional[tuple[float, float]]:
    """``(floor, mean)`` of the Miller-Madow CMI null with the candidate permuted within the strata, drawn as contingency tables (``StratifiedNull``): the within-stratum shuffle only changes the table of
    (x, y) counts of a stratum, and that table is a multivariate hypergeometric draw with the stratum's own margins, so a permutation costs O(strata x levels) instead of O(n). The null values are
    another random stream of the same distribution; ``None`` when the table would be too large (the shuffle loop runs)."""
    from ._cmi_strata_tables_njit import StratifiedNull
    from ._internals import dense_codes

    xd = dense_codes(inp.host_x())
    yd = dense_codes(inp.y)
    zd = dense_codes(sup.z)
    if (int(zd.max()) + 1) * (int(xd.max()) + 1) * (int(yd.max()) + 1) > _TABLE_NULL_MAX_CELLS:
        return None
    seed = int(inp.rng.integers(0, 2**31 - 1))
    nulls = StratifiedNull(xd, yd, zd, 1, debias=True).chunk(0, nperm, seed)
    return float(np.quantile(nulls, quantile)), float(np.mean(nulls))


def _swept_device_null(inp: _NullInputs, sup: _StratifiedSupport, nperm: int, quantile: float, seed: int, salt: int) -> Optional[tuple[float, float]]:
    """The device null where the per-host kernel-tuning cache (``cmi_perm_null_backend``) prefers it and STRICT-GPU has not already routed there; ``None`` otherwise (the host table null runs)."""
    from ._mi_greedy_cmi_fe import _cmi_gpu_enabled

    if nperm <= 1 or _cmi_gpu_enabled(n=inp.n_size, p=nperm, min_p=2):
        return None  # STRICT decides on its own branches below, the tuning cache is not consulted there
    try:
        from ._fe_cmi_perm_null_gpu import conditional_perm_null_gpu, perm_null_on_device

        if not perm_null_on_device(inp.n_size, operands=(inp.resident_or_host(),)):
            return None
        return conditional_perm_null_gpu(
            inp.resident_or_host(), inp.y, np.ascontiguousarray(sup.z, dtype=np.int64), order=sup.order, z_rank=sup.z_rank, n_permutations=nperm, quantile=quantile, seed=seed, salt=salt, codes_trusted=True
        )
    except Exception as exc:
        log_throttle(logger, "cmi_redundancy_null.device_failed", logging.WARNING, "swept device conditional perm-null failed (%s: %s); host table null", type(exc).__name__, exc)
        return None


def _conditional_cpu_null(inp: _NullInputs, sup: _StratifiedSupport, nperm: int, quantile: float) -> tuple[float, float]:
    """Host null: the contingency-table draw (``_conditional_table_null``) where it applies, else the exact per-perm loop: within-stratum shuffle of the candidate, one fixed-(y, z) CMI evaluation per draw."""
    if _table_null_enabled():
        tabled = _conditional_table_null(inp, sup, nperm, quantile)
        if tabled is not None:
            return tabled
    from ._mi_greedy_cmi_fe import cmi_from_binned_fixed_yz

    xh = inp.host_x()
    x_sorted = xh[sup.order]
    # bench-attempt-rejected (2026-07-05): dropping the per-perm ``np.empty_like`` + scatter
    # ``x_perm[order] = x_sorted[within]`` by pre-permuting ``y_i``/``z_i`` by ``order`` once and
    # passing ``x_sorted[within]`` directly (histogram is row-order invariant) measured only
    # 1.01-1.07x (bench_perm_null_row_order_hoist.py) AND was NOT bit-identical - reordering the
    # rows changes _renumber_joint's first-appearance cell labelling, so the entropy sum reduces in
    # a different order (~1e-13 drift). Not worth trading bit-identity for a win that vanishes to
    # 1.01x at n=30k (the njit CMI + argsort dominate, not the alloc/scatter).
    # bench-attempt-rejected (2026-07-21): batching this loop's per-perm ``np.argsort(z_rank + keys,
    # kind="stable")`` into ONE ``np.argsort(z_rank[:, None] + keys_all, axis=0, kind="stable")`` call,
    # mirroring the GPU branches' ``axis=0`` batching above - motivated by cProfile on a wellbore-50k
    # STRICT-CPU MRMR.fit showing np.ndarray.argsort at 1279s tottime / 6695s wall (19%), nearly all of
    # it here. Verified bit-identical (RNG draw order unchanged) but measured 0.63-0.75x - SLOWER, not
    # faster: an isolated microbench showed the argsort work itself costs the same either way (numpy's
    # axis=0 sort iterates columns internally, no real vectorisation win for argsort specifically), while
    # building the (n, n_perm) key matrix adds real allocation/broadcast overhead the streaming per-perm
    # version doesn't pay. Confirms this exact function's OWN note: the argsort/CMI eval is
    # genuine O(n log n) work, not alloc/dispatch overhead - there is no batching shortcut available on
    # the CPU path (unlike GPU, where the batching win comes from eliminating N kernel-launch overheads,
    # not from vectorising the sort itself). RE-MEASURED (bench_argsort_batch.py, paired/interleaved
    # trials, n=8000/25 strata-conditioned perms, verdict was previously caveated as measured under heavy
    # concurrent load): batched median 1.43x SLOWER, 14/15 interleaved trials slower, min-of-trial ratio
    # 1.50x slower -- the earlier verdict holds regardless of machine load; the caveat is resolved, this
    # is final. Left as the simple per-perm loop.
    # Intentional float64: permutation-null accumulator compared against the f64 observed CMI.
    # The shuffles of a block are built in one parallel kernel (the sort of each is the dearest line of this loop); the keys of a block are drawn at once, which is the stream of the per-permutation
    # draws (a generator fills an (m, n) request row by row), and the kernel sorts them as ``np.argsort(..., kind="stable")`` does, so every shuffle and every null value is unchanged.
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    from ._numba_utils import within_stratum_shuffles

    # Intentional float64: permutation-null accumulator compared against the f64 observed CMI
    nulls = np.empty(nperm, dtype=np.float64)
    block = max(1, min(64, 20_000_000 // max(1, inp.n_size)))
    for start in range(0, nperm, block):
        m = min(block, nperm - start)
        keys = inp.rng.random((m, inp.n_size))
        x_perm = np.empty((m, xh.shape[0]), dtype=xh.dtype)
        with parallel_kernel_entry():
            within_stratum_shuffles(keys, sup.z_rank, sup.order, x_sorted, x_perm)
        for r in range(m):
            nulls[start + r] = float(cmi_from_binned_fixed_yz(x_perm[r], sup.y_i, sup.z_i, sup.h_yz, sup.h_z, sup.k_yz, sup.k_z, sup.n_f))
    return float(np.quantile(nulls, quantile)), float(np.mean(nulls))


def _conditional_perm_null(
    cand_bin: np.ndarray,
    y_bin: np.ndarray,
    z_support: Optional[np.ndarray],
    *,
    n_permutations: int = _CMI_FLOOR_PERMUTATIONS,
    quantile: float = _CMI_FLOOR_QUANTILE,
    seed: int = 0,
    salt: int = 0,
    precomp_cards: Optional[tuple] = None,
    z_support_dev=None,
) -> tuple[float, float]:
    """Conditional-permutation null for ``CMI(cand; y | z_support)``.

    ``precomp_cards`` (k_z, k_xz, k_yz, k_xyz): the OCCUPIED-cell cardinalities for THIS candidate, already
    computed by the round-level ``batched_cmi_gpu(return_cards=True)`` workload. When supplied (conditional
    path), the analytic-null df reuses them instead of recomputing the per-candidate ``joint_cardinalities_cupy``
    (the same occupied-cell definition -> bit-identical df), eliminating a redundant 4-histogram device call
    per fallback candidate.

    ``salt`` mixes a per-candidate value into the RNG (via ``SeedSequence([seed, salt])``) so each
    candidate's null is drawn from an INDEPENDENT stream. Without it every candidate in a greedy round
    reused the identical permutation key sequence, correlating their floors/null-means and making the
    per-candidate significance test (leg 1) not independent. Callers pass a stable per-candidate salt.

    Reuses the production within-stratum permutation infrastructure
    (``conditional_permutation_test``): the candidate column is permuted WITHIN
    each support stratum, preserving the ``cand | support`` distribution, so the
    null measures the CMI a candidate of the SAME conditional marginal would show
    by chance.

    Returns ``(floor, null_mean)``:

      * ``floor``  - the ``quantile`` of the null distribution; the
                         data-derived SIGNIFICANCE bar (leg 1).
      * ``null_mean`` - the MEAN of the null distribution; an estimate of the
                         candidate's finite-sample CMI BIAS at this n. Subtracted
                         from the observed CMI to form the n-invariant DEBIASED
                         EXCESS that the relative-gap leg (leg 2) compares (the
                         bias is present in both ``cmi_obs`` and ``null_mean`` and
                         cancels). The within-stratum shuffle reproduces the SAME
                         bias because it leaves ``cand | support`` (hence the
                         occupied-cell structure that drives the bias) intact.

    When ``z_support`` is ``None`` (the seed step, nothing to condition on) the
    null is the MARGINAL-permutation null: ``cand`` is freely shuffled and the
    null statistic is the marginal ``MI(cand_perm; y)``. This debiases the seed
    anchor on the SAME footing as the conditional candidates, so every admitted
    feature's relative-bar anchor is a debiased excess.
    """
    # Sparse, renumber-based plug-in CMI/MI - the SAME estimator used for the
    # observed value (``_cmi_from_binned``), so the floor / null mean and the
    # point estimate are directly comparable, and the memory stays bounded by n
    # (no dense (K_x, K_y, K_z) contingency allocation when the frozen support's
    # joint cardinality climbs into the thousands).
    inp = _NullInputs(cand_bin, y_bin, seed, salt)

    analytic = _analytic_cmi_null(inp, z_support, z_support_dev, precomp_cards, quantile)
    if analytic is not None:
        return analytic

    if z_support_dev is not None and getattr(z_support_dev, "size", 0) > 0:
        resident = _resident_support_null(inp, z_support_dev, n_permutations, quantile, seed, salt)
        if resident is not None:
            return resident
        # GPU path unavailable/failed -> materialise host z once for the host order/z_rank fallback below.
        if z_support is None:
            import cupy as _cp

            z_support = np.ascontiguousarray(_cp.asnumpy(z_support_dev), dtype=np.int64).ravel()

    if (z_support is None or z_support.size == 0) and z_support_dev is None:
        return _marginal_perm_null(inp, n_permutations, quantile, seed, salt)

    # BUG FOUND AND FIXED (wellbore-100k additive-fusion crash): when n_permutations<=1
    # or _cmi_gpu_enabled(...) is False, the ``z_support_dev is not None and ... n_permutations>1``
    # GPU-path block above (which is the only place that materializes ``z_support`` from a
    # device-only ``z_support_dev``) is skipped entirely, and the marginal-null branch right above
    # this line only fires when ``z_support_dev is None`` too - so a caller passing
    # ``z_support=None, z_support_dev=<resident array>`` with those conditions fell through to the
    # unconditional ``ascontiguousarray(None, ...)`` below with a real TypeError, not a clean
    # fallback. Materialize here as the final safety net, regardless of which branch above ran.
    if z_support is None and z_support_dev is not None:
        import cupy as _cp

        z_support = np.ascontiguousarray(_cp.asnumpy(z_support_dev), dtype=np.int64).ravel()
    sup = _stratified_support_cached(inp, np.ascontiguousarray(z_support, dtype=np.int64).ravel())
    if not sup.has_groups:
        return 0.0, 0.0
    nperm = int(n_permutations)
    swept = _swept_device_null(inp, sup, nperm, quantile, seed, salt)
    if swept is not None:
        return swept
    for gpu_null in (
        lambda: _conditional_gpu_resident_null(inp, sup, nperm, quantile, seed, salt),
        lambda: _conditional_batched_gpu_null(inp, sup, nperm, quantile),
    ):
        result = gpu_null()
        if result is not None:
            return result
    return _conditional_cpu_null(inp, sup, nperm, quantile)


def _conditional_perm_n_precomp_cards_supplied_never(cand_bin, cand_dev):
    """Block of _conditional_perm_null starting at ``try:``."""
    try:
        import cupy as _cp_c

        if isinstance(cand_bin, _cp_c.ndarray):
            cand_dev = cand_bin.astype(_cp_c.int64, copy=False).ravel()
    except Exception as e:
        logger.warning("cupy candidate-code conversion failed, falling back to the host path: %s", e)
        cand_dev = None
    return cand_dev


def _conditional_perm_n_label_invariant_same_df(precomp_cards, n_size, cand_dev, _host_x, y, _z, z_support_dev, _ks):
    """Block of _conditional_perm_null starting at ``if precomp_cards is not None:``."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _cmi_gpu_enabled

    if precomp_cards is not None:
        # round-batched cards (same occupied-cell definition -> bit-identical df); no per-cand call
        _ks = precomp_cards
    elif _cmi_gpu_enabled(n=n_size, p=1):
        try:
            from mlframe.feature_selection.filters._mi_greedy_cmi_fe import joint_cardinalities_cupy

            # RESIDENT candidate code + RESIDENT support (joint_cardinalities_cupy resident-input
            # branch) -> no re-upload at the ``card_cand_x`` / ``cmi_z`` sites; host code otherwise.
            _ks = joint_cardinalities_cupy(cand_dev if cand_dev is not None else _host_x(), y, _z if _z is not None else z_support_dev)
        except Exception as e:
            logger.warning("joint_cardinalities_cupy failed, falling back to the host cardinality path: %s", e)
            _ks = None
    return _ks
