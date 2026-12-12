"""Pre-loop operand setup for ``check_prospective_fe_pairs`` (carved 2026-06-22,
Tier E - third sibling).

Two verbatim setup blocks lifted out of ``_pairs_core.check_prospective_fe_pairs``
so the parent orchestration drops under the 1k-LOC ceiling:

  * ``_fit_prewarp_and_gate_med`` - the per-operand learned pre-warp (rank-1 ALS,
    out-of-sample validation) + the per-operand median-gate fit. Returns the four
    fitted-state objects the rest of the pair search consumes.
  * ``_build_operand_table`` - the unary-materialise loop that fills
    ``transformed_vars`` (in place) + the ``{(var, unary): col}`` index, plus the
    gated GPU-resident operand-table mirror. Returns ``vars_transformations``.

Carved straight: every local read is now an explicit parameter, the lazy
framework imports are passed in, and the in-place ``transformed_vars`` fill is
preserved (the parent passes the same preallocated array). Selection / fitted
state / RNG are byte-for-byte identical to the pre-carve in-function blocks.
"""
from __future__ import annotations

from typing import Any

import logging

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from numpy.polynomial.hermite import hermval

from .._gpu_resident_operand_build import BATCH_UNARY_NAMES, fill_deferred_columns
from ._pairs_gates import _GATE_MED_UNARY, _PREWARP_UNARY, _gate_med_apply
from mlframe.utils.log_throttle import log_throttle

_module_logger = logging.getLogger(__name__)

# Tail-heaviness gate for the prewarp ALS target, as std / (IQR / 1.349): ~1 Gaussian, 1.5 Student-t(3), 1.9 lognormal,
# 5.5 for a polynomial product P(a)*Q(b) of Gaussians (whose tail IS the pair signal, and clipping it cost the F-POLY
# prewarp fit 0.996 -> 0.948 downstream R^2), 116-141 for a target with an additive ``a**2/b`` term (b ~ U(0,1)). 20
# only fires when the variance is carried by a sliver of rows unrelated to the typical pair.
_PREWARP_Y_TAIL_RATIO = 20.0
_PREWARP_Y_CLIP_Q = 0.01


def winsorize_heavy_tailed_target(y: np.ndarray) -> np.ndarray:
    """Clip a heavy-tailed prewarp ALS target to its [1%, 99%] quantiles; return light-tailed targets unchanged.

    The rank-1 ALS warp is a least-squares fit, so a target whose variance sits in a thin tail (``0.2*a**2/b`` with
    ``b ~ U(0,1)`` reaches 3.5e3 while the median is 0.2) makes every pair's warp chase those few rows: on
    ``y = 0.2 a**2/b + f/5 + log(2c) sin(d/3)`` the fitted ``g(c)*h(d)`` carried MI 0.13 about y instead of 0.31 with the
    tail clipped, so the genuine (c, d) interaction was never engineered. The warps only need to track y's shape
    (the pair search scores them by MI, which the clipping of 2% of rows barely moves)."""
    finite = y[np.isfinite(y)]
    if finite.size < 20:
        return y
    q_lo, q25, q75, q_hi = np.quantile(finite, [_PREWARP_Y_CLIP_Q, 0.25, 0.75, 1.0 - _PREWARP_Y_CLIP_Q])
    iqr_sd = (q75 - q25) / 1.349
    if not iqr_sd > 0.0 or float(np.std(finite)) <= _PREWARP_Y_TAIL_RATIO * iqr_sd:
        return y
    # Wrapped for the same reason as unary.py's clip: numpy 2.4's stub returns Any from clip.
    return np.asarray(np.clip(y, q_lo, q_hi))


def _should_bind_prewarp(has_binding: bool, spec, held_gain: float, gain: float) -> bool:
    """Whether a var takes ``spec`` from the pair being scored: always for its first pairing, then only if the held pairing captured no interaction.

    Rebinding on any larger gain moved warps between pairs that were all synergistic, and on three fixtures it swapped a clean library form for a
    prewarp, kept a redundant sub-term and emptied the orthogonal-basis layer; so only a var whose held gain is <= 0 moves, and only to a pairing with a positive gain.
    """
    return not has_binding or (spec is not None and held_gain <= 0.0 and gain > max(held_gain, 0.0))


def _prewarp_pair_synergy_gains(pairs, y, apply_operand_prewarp) -> list:
    """The synergy gain of a batch of ``(vals_a, vals_b, spec_a, spec_b)`` pairs: the three correlations of every measurable pair come from one kernel-tuned batch call; ``-inf`` for the rest."""
    gains = [-np.inf] * len(pairs)
    cols_a, cols_b, idx = [], [], []
    try:
        yy = np.nan_to_num(np.asarray(y, dtype=_crit_np_dtype()))
        for i, (va, vb, sa, sb) in enumerate(pairs):
            if sa is None or sb is None:
                continue
            try:
                cols_a.append(np.nan_to_num(np.asarray(apply_operand_prewarp(np.asarray(va, dtype=_crit_np_dtype()), sa), dtype=_crit_np_dtype())))
                cols_b.append(np.nan_to_num(np.asarray(apply_operand_prewarp(np.asarray(vb, dtype=_crit_np_dtype()), sb), dtype=_crit_np_dtype())))
                idx.append(i)
            except Exception as e:
                log_throttle(_module_logger, "prewarp_synergy_gain_failed", logging.WARNING, "prewarp pair synergy gain failed (%s: %s); keeping the earlier binding.", type(e).__name__, e)
        if idx:
            from .._pairs_setup_corr_ktc import pair_synergy_corr_auto

            c = pair_synergy_corr_auto(np.stack(cols_a, axis=1), np.stack(cols_b, axis=1), yy)
            for k, i in enumerate(idx):
                gains[i] = float(c[k, 0] - max(c[k, 1], c[k, 2]))
    except Exception as e:
        log_throttle(_module_logger, "prewarp_synergy_gain_failed", logging.WARNING, "prewarp pair synergy gain failed (%s: %s); keeping the earlier binding.", type(e).__name__, e)
    return gains


def _bind_pending_prewarps(pending: list, y, apply_operand_prewarp, spec_by_var: dict, bind_gain: dict) -> None:
    """Bind the warps of the fitted pairs in pair order, with the synergy gains of the whole chunk from one batched correlation call; empties ``pending``."""
    gains = _prewarp_pair_synergy_gains([(p[2], p[3], p[4], p[5]) for p in pending], y, apply_operand_prewarp)
    for (va, vb, _, _, sa, sb), gain in zip(pending, gains):
        for v, spec in ((va, sa), (vb, sb)):
            if _should_bind_prewarp(v in spec_by_var, spec, bind_gain.get(v, -np.inf), gain):
                spec_by_var[v] = spec
                bind_gain[v] = gain
    pending.clear()


def _fit_prewarp_and_gate_med(
    *,
    prospective_pairs,
    prewarp_enable,
    prewarp_y,
    prewarp_y_continuous,
    prewarp_basis,
    prewarp_max_degree,
    prewarp_min_val_corr,
    fe_gate_med_enable,
    original_cols,
    _use_subsample,
    _full_n_rows,
    _sample_idx,
    _extval_raw_col,
):
    """Fit the per-operand pre-warp specs + median-gate medians. Returns
    ``(_prewarp_active, _prewarp_spec_by_var, _gate_med_active,
    _gate_med_median_by_var)``.

    CAVEAT: when ``_use_subsample`` is set, both the prewarp ALS coefficients and the gate-med medians are estimated on the
    pair-search SUBSAMPLE (``_sample_idx``), not on full n - deliberately, so they align with the subsampled operand values
    the pair search scores against. They are therefore subsample estimates and may differ slightly from a full-n fit. This is
    safe by construction: the FROZEN constant is stored on the survivor recipe and replayed closed-form (leak-free), so the
    transform-time column is an exact function of the stored constant regardless of how that constant was estimated."""
    # PER-OPERAND PRE-WARP setup. When enabled, fit ONE learned
    # 1-D pre-warp per raw operand against the (subsample-aligned) target, and
    # expose it as an extra pseudo-unary named ``_PREWARP_UNARY`` so the existing
    # unary x unary x binary search naturally considers ``binary(prewarp(a),
    # prewarp(b))``, ``binary(prewarp(a), b)`` etc. The fitted spec per var is
    # kept in ``_prewarp_spec_by_var`` for survivor recipe construction; warped
    # values are written into ``transformed_vars`` like any other unary.
    _prewarp_active = bool(prewarp_enable) and prewarp_y is not None
    _prewarp_spec_by_var: dict[int, dict] = {}
    _prewarp_y_eff = None
    if _prewarp_active:
        apply_operand_prewarp, fit_pair_prewarp_als, _prewarp_y_eff, _operand_vals, _prewarp_generalises, _pw_bind_gain = _fit_prewarp_and_gate_med_part1(
            prewarp_y_continuous, prewarp_y, _use_subsample, _full_n_rows, _sample_idx, _extval_raw_col, prewarp_min_val_corr, prewarp_basis,
            prewarp_max_degree,
        )
        _pending: list = []

        for raw_vars_pair, _ in prospective_pairs.keys():
            _va, _vb = raw_vars_pair[0], raw_vars_pair[1]
            _vals_a = _operand_vals(_va)
            _vals_b = _operand_vals(_vb)
            if _vals_a is None or _vals_b is None:
                continue
            # Reject the warp for this pair if it does not generalise out-of-sample
            # (overfit-on-noise). Leaves the operands unregistered -> the pair search
            # falls back to the library unaries, which do not overfit.
            if not _prewarp_generalises(_vals_a, _vals_b):
                continue
            _sa, _sb = fit_pair_prewarp_als(
                _vals_a, _vals_b, _prewarp_y_eff,
                basis=prewarp_basis, max_degree=prewarp_max_degree,
            )
            # the fits do not depend on the binding state: the gains of a chunk are measured together, the bindings then follow in pair order
            _pending.append((_va, _vb, _vals_a, _vals_b, _sa, _sb))
            if len(_pending) >= 32:
                _bind_pending_prewarps(_pending, _prewarp_y_eff, apply_operand_prewarp, _prewarp_spec_by_var, _pw_bind_gain)
        _bind_pending_prewarps(_pending, _prewarp_y_eff, apply_operand_prewarp, _prewarp_spec_by_var, _pw_bind_gain)

    # PER-OPERAND MEDIAN GATE setup. When enabled, fit ONE TRAIN
    # median per raw operand (on the subsample-aligned slice, exactly like the
    # operand values the unary search consumes) and expose it as an extra
    # pseudo-unary named ``_GATE_MED_UNARY``. The fit is a single ``np.median``
    # per operand - no supervision, no held-out validation (a median does not
    # overfit). The fitted float per var is kept in ``_gate_med_median_by_var``
    # for survivor recipe construction; the gated 0/1 column is written into
    # ``transformed_vars`` like any other unary. Operands missing from
    # ``original_cols`` or with no usable variance leave the pseudo-unary
    # unregistered for that var (search falls back to the real unaries).
    _gate_med_active = bool(fe_gate_med_enable)
    _gate_med_median_by_var: dict[int, float] = {}
    if _gate_med_active:
        for raw_vars_pair, _ in prospective_pairs.keys():
            for _gv in raw_vars_pair:
                if _gv in _gate_med_median_by_var:
                    continue
                if _gv not in original_cols:
                    continue
                # Q8: shared {var: raw-ndarray} memo (bit-identical extract).
                _gvals = _extval_raw_col(_gv)
                if _gvals is None:
                    continue
                _gf = np.asarray(_gvals, dtype=_crit_np_dtype())
                _gmed = float(np.nanmedian(_gf)) if _gf.size else 0.0
                if not np.isfinite(_gmed):
                    continue
                # The comment claimed "Reject no-variance
                # operands (a constant gate is dead)" but the ONLY guard was the isfinite check above,
                # which does not reject a literal constant, non-finite-safe operand (a degenerate/dummy
                # column with a well-defined finite median) - it registered under gate_med and
                # materialised an all-zero dead column ((x > median) == False everywhere when x is
                # constant), wasting unary+binary+MI-sweep work for every constant column whenever
                # fe_gate_med_enable=True. Add the variance guard the comment already promised.
                _gfinite = _gf[np.isfinite(_gf)]
                if _gfinite.size == 0 or float(np.nanmax(_gfinite) - np.nanmin(_gfinite)) <= 0.0:
                    continue
                _gate_med_median_by_var[_gv] = _gmed
    return _prewarp_active, _prewarp_spec_by_var, _gate_med_active, _gate_med_median_by_var


def _fit_prewarp_and_gate_med_part1(
    prewarp_y_continuous: Any, prewarp_y: Any, _use_subsample: Any, _full_n_rows: Any, _sample_idx: Any, _extval_raw_col: Any, prewarp_min_val_corr: Any,
    prewarp_basis: Any, prewarp_max_degree: Any,
) -> tuple[Any, ...]:
    """Extracted block of ``_fit_prewarp_and_gate_med`` (part 1); returns the names the caller still uses."""
    from ..hermite_fe import apply_operand_prewarp, fit_pair_prewarp_als
    # The ALS reconstruction target: prefer the CONTINUOUS y when supplied (it
    # is the faithful least-squares target; the binned ``classes_y`` codes the
    # target-rebin guard produces are for the MI screen, not for reconstructing
    # a continuous f(a)*g(b)). Fall back to ``classes_y`` codes when no
    # continuous target was threaded (legacy / non-numeric / multi-output y).
    _pw_y_src = prewarp_y_continuous if prewarp_y_continuous is not None else prewarp_y
    _pw_y = np.asarray(_pw_y_src)
    if _use_subsample and _pw_y.shape[0] == _full_n_rows:
        _pw_y = _pw_y[_sample_idx]
    _prewarp_y_eff = winsorize_heavy_tailed_target(np.ascontiguousarray(_pw_y, dtype=np.float64))  # Intentional float64: pair prewarp fit inputs stay float64 (heavy-tail strict fit-vs-spec comparison)

    # JOINT per-pair ALS pre-fit. For each prospective pair fit BOTH operand
    # warps together (rank-1 ALS); an independent 1-D fit cannot recover the
    # b-side of a product target whose b-marginal is ~0. First pairing wins
    # for a var shared across pairs (pairs are processed most-prospective-
    # first, so a shared var binds to its strongest interaction). None specs
    # leave the pseudo-unary unregistered for that var.
    # Q8: route the prewarp operand extraction through the SHARED
    # ``_extval_raw_col`` memo (the single {var: raw-ndarray} cache) instead of a
    # second un-memoised ``X.iloc[...].values`` per call. The prewarp loop reads each
    # pair's two operands, and a var shared across many prospective pairs was previously
    # re-extracted once PER pair; the shared memo extracts each distinct var ONCE.
    # Bit-identical: ``_extval_raw_col`` performs the IDENTICAL ``.values`` / ``.to_numpy()``
    # extract (same None-on-missing guard) - only the redundant re-reads are removed.
    _operand_vals = _extval_raw_col

    # OUT-OF-SAMPLE PREWARP VALIDATION. The ALS prewarp is a
    # SUPERVISED per-operand fit; at small n it overfits noise operands (the
    # in-sample uplift is inflated by the fit AND by the multiple operand/pair
    # comparisons), so a noise-paired warp clears the in-sample uplift gate,
    # gets engineered, and ABSORBS a genuine feature - the raw column then
    # reads as redundant and is dropped, leaving a noise-diluted feature
    # (measured: a genuine X5 dropped at n=500). Guard: fit the warp on a TRAIN
    # slice and keep it only if its rank-1 reconstruction f(a)*g(b) still tracks
    # y on a HELD-OUT slice. Genuine synergy (incl. zero-marginal XOR) and
    # genuine non-monotone inners generalise; overfit-on-noise collapses on the
    # held-out slice. At large n train ~= full so genuine recovery is untouched.
    # ``fe_pair_prewarp_min_val_corr`` (default 0.08) is the held-out floor; 0.0
    # restores the legacy in-sample-only fit.
    _pw_min_val_corr = float(prewarp_min_val_corr or 0.0)
    _pw_n = int(_prewarp_y_eff.shape[0]) if hasattr(_prewarp_y_eff, "shape") else len(_prewarp_y_eff)
    # Deterministic stride split (no RNG): every 3rd row -> validation (~33%).
    _pw_cv_ok = _pw_min_val_corr > 0.0 and _pw_n >= 60
    if _pw_cv_ok:
        _val_mask = np.arange(_pw_n) % 3 == 0
        _tr_mask = ~_val_mask
        _y_tr = _prewarp_y_eff[_tr_mask]
        _y_val = _prewarp_y_eff[_val_mask] - float(np.mean(_prewarp_y_eff[_val_mask]))

    def _prewarp_generalises(_va_full, _vb_full):
        """True if an ALS warp fit on the train slice still tracks y on the
            held-out slice (rank-1 reconstruction correlation >= floor)."""
        # Operands are read from the (already subsampled) pair-search frame and the target is cut to the same rows, so their lengths agree on
        # every correct path. A mismatch means the rows are misaligned: no warp fit on them is meaningful, validated or not, so reject before
        # the CV switch. Accepting here used to skip the held-out check and let the full ALS fit pair operand rows with the wrong target rows.
        _len_a = int(np.asarray(_va_full).reshape(-1).shape[0])
        _len_b = int(np.asarray(_vb_full).reshape(-1).shape[0])
        if _len_a != _pw_n or _len_b != _pw_n:
            log_throttle(
                _module_logger, "prewarp_operand_length_mismatch", logging.WARNING,
                "prewarp operand length (%d, %d) differs from the target's %d rows; the rows are misaligned, REJECTING the warp.",
                _len_a, _len_b, _pw_n,
            )
            return False
        if not _pw_cv_ok:
            return True  # CV disabled / n too small -> accept (legacy behaviour)
        try:
            _a = np.asarray(_va_full, dtype=np.float64).reshape(-1)  # Intentional float64: pair prewarp fit inputs stay float64 (heavy-tail strict fit-vs-spec comparison)
            _b = np.asarray(_vb_full, dtype=np.float64).reshape(-1)  # Intentional float64: pair prewarp fit inputs stay float64 (heavy-tail strict fit-vs-spec comparison)
            _sa_tr, _sb_tr = fit_pair_prewarp_als(
                _a[_tr_mask], _b[_tr_mask], _y_tr,
                basis=prewarp_basis, max_degree=prewarp_max_degree,
            )
            if _sa_tr is None or _sb_tr is None:
                return False
            _wa = apply_operand_prewarp(_a[_val_mask], _sa_tr)
            _wb = apply_operand_prewarp(_b[_val_mask], _sb_tr)
            _recon = _wa * _wb
            if float(np.std(_recon)) < 1e-12 or float(np.std(_y_val)) < 1e-12:
                return False
            # measure-experiment-rejected (2026-06-03): a dcor / MI held-out
            # floor (to recover non-monotone XOR prewarps that |corr| might
            # under-credit at small n) gives NO gain. The rank-1 reconstruction
            # f(a)*g(b) is FIT to approximate y, so it is linear-in-y by
            # construction -> |Pearson| is the right measure and is already
            # high for genuine synergy (XOR-sign reconstruction |corr| 0.64-0.75
            # at n=200, far above this 0.08 floor); benched 0/20 cases where
            # |corr|<floor BUT dcor>=0.15 across mul/xor-sign/sq*abs/a*sin(b).
            return abs(float(np.corrcoef(_recon, _y_val)[0, 1])) >= _pw_min_val_corr
        except Exception as e:
            # ACCEPT was the wrong fallback direction: this closure's entire job is to prove, on held-out
            # rows, that the warp helps. A failure means there is NO such evidence, yet returning True
            # promoted an unvalidated (possibly distorted) operand into the engineered set -- the gate
            # switching itself off in exactly the conditions that trip it. Reject instead: losing one
            # candidate warp is strictly cheaper than admitting an unchecked one, and ``False`` is
            # already an ordinary outcome of this closure. Throttled warning (per-pair hot path) so a
            # validator that starts failing is discoverable rather than silently permissive.
            log_throttle(
                _module_logger, "prewarp_heldout_validation_failed", logging.WARNING,
                "prewarp held-out correlation validation failed (%s: %s); REJECTING the warp (no held-out evidence).",
                type(e).__name__, e,
            )
            return False

    # bench-attempt-rejected (2026-06-20): "skip the ALS prewarp fit when the clean-form
    # demotion (commit 3e62742e) would discard it anyway" was investigated and NOT shipped.
    # (1) A per-pair MEMO / cross-chunk shared cache to drop "wasted" refits was a NO-OP:
    # instrumentation showed every distinct (var_a, var_b) index pair is already fit EXACTLY
    # ONCE per FE step (memo never hit a duplicate). The apparent "32 full fits / 8 distinct
    # pairs" signal was a measurement artifact - distinct var-index pairs collided under a
    # first-2-operand-values signature; there is no redundant fitting to eliminate, so the
    # batched/shared-factorisation lever (B) has no target.
    # (2) A PRE-SCREEN (A) - skip the fit when the prewarp cannot clear the +5% demotion bar
    # - needs the clean-form's continuous-y |corr|, but that is the best NON-prewarp ENGINEERED
    # config (unary x unary x binary), i.e. the very search being timed; it is not cheaply
    # computable before the fit. The cheap proxy max(best_single_unary|corr(a)|,|corr(b)|) does
    # NOT separate cleanly: measured prewarp_recon/best_single_unary ratio on the canonical
    # demoted pairs ranged 1.00-1.12 while the genuinely-non-monotone RETAINED case
    # (y=(a**3-2a)*(b**2-b)) ranged 1.05-1.47 - overlapping bands, so any skip threshold safe
    # for the prewarp_retained pin (>=1.36) would leave most demoted pairs unskipped, and a
    # tighter one would risk pruning the retained case. The whole lstsq/ALS stage is only ~2.8s
    # of a ~128s canonical n=100k fit (~2.2%), and only a fraction is safely skippable, so the
    # bounded, selection-risky win does not clear the bar. Left as the exact per-pair fit.
    # A var's warp is fit JOINTLY with one partner, but the var-keyed column is shared by every pair it enters, so the binding
    # decides which interaction the warp can express. Binding to the first (most-prospective) pairing let a strong but
    # additive partner claim the var: on y = 0.2*a**2/b + f/5 + log(2c)*sin(d/3) pair (a,c) ranks before (c,d), and the
    # c-warp fit against a gives prewarp(c)*prewarp(d) MI 0.23 about y, against 0.31 with the c-warp fit against d. Each
    # var now binds to the pair whose rank-1 product carries the most |corr(y)| BEYOND its own two factors (the synergy the
    # joint fit exists for); the first pairing still wins ties, so a var with no synergistic partner keeps its legacy warp.
    _pw_bind_gain: dict = {}
    return apply_operand_prewarp, fit_pair_prewarp_als, _prewarp_y_eff, _operand_vals, _prewarp_generalises, _pw_bind_gain


def _build_operand_table(
    *,
    prospective_pairs,
    transformed_vars,
    _unary_names_eff,
    unary_transformations,
    _extval_raw_col,
    _prewarp_active,
    _prewarp_spec_by_var,
    _gate_med_median_by_var,
    cols,
    verbose,
    logger,
    gpu_compatible_unary_names,
):
    """Materialise the deduped unary operand table into ``transformed_vars`` (in
    place) and build the ``{(var, unary): col}`` index; build the gated
    GPU-resident operand-table mirror. Returns ``vars_transformations``."""
    # Lazy import (parent-resident helper; only needed for the prewarp pseudo-unary column).
    vars_transformations: dict[Any, Any] = {}
    # GPU-RESIDENT OPERAND TABLE (phase 1, gated). Record each successfully-built operand column's
    # (col_idx, raw_vals, unary_name) so a GPU-resident mirror of ``transformed_vars`` can be produced ON
    # the device (the bulk plain-unary columns rebuilt via _unary_apply; prewarp/gate_med/poly copied from
    # the host) - removing the materialise H2D. Populated only when the gate is on (else stays empty/cheap).
    from .._gpu_resident_fe import _cuda_present
    # fe_gpu_resident_operands_enabled's HOME module is _gpu_resident_materialise (carved there);
    # _gpu_resident_select only RE-EXPORTS it via a bottom-of-module rebind loop. That re-export is NOT present
    # under a partial-init import cycle: when _gpu_resident_materialise is imported first, _gpu_resident_select's
    # rebind loop runs while _gpu_resident_materialise is mid-top-import (the name not yet defined), so the
    # re-export is silently skipped and importing it from _gpu_resident_select raises ImportError - which the
    # try/except below then swallows, DISABLING the GPU-resident operand build (a silent residency regression).
    # Import from the HOME module so the name is always present regardless of sibling import order.
    from .._gpu_resident_materialise import fe_gpu_resident_operands_enabled
    _resident_operands_on = False
    try:
        _resident_operands_on = fe_gpu_resident_operands_enabled() and _cuda_present()
    except Exception as e:
        log_throttle(_module_logger, "pairs_setup_resident_check", logging.WARNING, "fe_gpu_resident_operands_enabled/_cuda_present check failed, defaulting to non-resident: %s", e)
        _resident_operands_on = False
    _operand_col_specs: list | None = [] if _resident_operands_on else None
    _table_on_device = _operand_col_specs is not None and _operand_table_fits_vram(transformed_vars)
    # The plain float unaries the device table rebuilds are not computed on the host first: they are copied back from the device table after its build (one read for all of
    # them), and computed on the host only where the build does not make them (the upload route, a column it copies from the host, a failed build).
    _deferred: dict | None = {} if _table_on_device and _device_rebuilds_plain_columns(transformed_vars) else None
    i = 0
    _materialise_pair_operands(prospective_pairs, _extval_raw_col, _unary_names_eff, unary_transformations, _prewarp_spec_by_var, _gate_med_median_by_var, vars_transformations, transformed_vars, i, gpu_compatible_unary_names, logger, cols, _operand_col_specs, _deferred)

    # GPU-RESIDENT OPERAND TABLE (phase 1, gated): now that ``transformed_vars`` + ``vars_transformations``
    # are fully built, produce a DEVICE mirror whose bulk plain-unary columns are rebuilt ON the GPU (from
    # the resident raw inputs via _unary_apply) and the fitted/special columns copied from the host, then
    # register it so ``_resident_operand_table`` returns the device array WITH NO H2D (the materialise
    # consumes it transfer-free). The host ``transformed_vars`` is unchanged (the CPU pair-search / discretize
    # readers still use it). Any failure -> skip (the materialise H2Ds the host table as before; never a
    # correctness or availability regression). Any allocated tail columns past the used width (``i`` <
    # n_operands when some (var,tr) raised + were skipped) have no spec -> the builder zero-fills them; the
    # materialise never reads them (operand indices are always < the used width), so their content is moot.
    if _table_on_device and len(vars_transformations) > 0:
        try:
            from .._gpu_resident_fe import build_resident_operand_table, register_prebuilt_operand_table
            # Build a FULL-WIDTH (n, n_operands) device mirror keyed on the SAME ``transformed_vars`` object
            # the materialise / _resolve_col paths pass: GPU-build the plain-unary columns from col_specs,
            # copy every other column (incl. any unused tail) from the host. Registered against the full
            # array so ``_resident_operand_table`` matches it by identity + shape.
            _dev_tv, _n_gpu, _n_cpu = build_resident_operand_table(transformed_vars, _operand_col_specs, deferred=_deferred)
            if _deferred:
                import cupy as cp

                _cols = np.fromiter(sorted(_deferred), dtype=np.int64, count=len(_deferred))
                transformed_vars[:, _cols] = cp.asnumpy(_dev_tv[:, cp.asarray(_cols)])
                _deferred.clear()
            register_prebuilt_operand_table(transformed_vars, _dev_tv)
            if verbose:
                logger.info(
                    "check_prospective_fe_pairs: GPU-resident operand table built " "(%d GPU-built columns, %d host-copied; materialise H2D skipped).",
                    _n_gpu,
                    _n_cpu,
                )
        except Exception:
            log_throttle(logger, "pairs_setup_resident_table", logging.WARNING, "GPU-resident operand-table build failed; falling back to host H2D.", exc_info=True)
    fill_deferred_columns(transformed_vars, _deferred)  # whatever the device did not hand back is computed on the host, so every host reader sees a full table
    return vars_transformations


def _device_rebuilds_plain_columns(transformed_vars) -> bool:
    """Whether the device table of this shape rebuilds the plain unary columns (the kernel-tuning choice), rather than uploading the host table."""
    from .._gpu_resident_operand_build import operand_table_device_chosen

    return bool(operand_table_device_chosen(int(transformed_vars.shape[0]), int(transformed_vars.shape[1])))


def _operand_table_fits_vram(transformed_vars) -> bool:
    """Whether a device mirror of ``transformed_vars`` leaves the absolute VRAM cushion intact (False routes to the host H2D path)."""
    from .._fe_gpu_vram import fe_gpu_has_vram_cushion

    return fe_gpu_has_vram_cushion(int(transformed_vars.shape[0]) * int(transformed_vars.shape[1]) * 4)


def _apply_plain_unary(tr_name, tr_func, vals, transformed_vars, i, gpu_compatible_unary_names) -> None:
    """Write ``tr_func(vals)`` into ``transformed_vars[:, i]``, on the device when the tuned crossover picks cupy for this op and size."""
    # WAVE 5 (1/4): if CUDA is available, the
    # transformation is GPU-compatible, AND the
    # column is large enough to amortise the H2D
    # + D2H round trip, run the elementwise op on
    # GPU via cupy. The numpy-vs-cupy crossover for
    # this n_samples is resolved per-host via the
    # shared get_or_tune orchestrator (kernel
    # "unary_elementwise"), with the old fixed
    # ~500k-cell breakeven as the measurement-backed
    # fallback. A "cupy" choice is still gated below
    # on live CUDA availability + per-op compat.
    _gpu_used = False
    from pyutilz.performance.kernel_tuning import array_location

    from mlframe.feature_selection.filters._unary_elementwise_tuning import unary_elementwise_backend_choice
    # residency-aware: VRAM-resident input skips H2D, which flips the
    # numpy/cupy crossover (measured), so pass where ``vals`` lives.
    _want_gpu = unary_elementwise_backend_choice(int(vals.size), array_location(vals), operands=(vals,)) == "cupy"
    if _want_gpu and tr_name in gpu_compatible_unary_names():
        try:
            from mlframe.feature_selection.filters._gpu_policy import cuda_available_for_run
            if cuda_available_for_run():
                import cupy as cp
                _cp_fn = getattr(cp, tr_name, None)
                if _cp_fn is not None:
                    d_vals = cp.asarray(vals)
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        d_res = _cp_fn(d_vals)
                    transformed_vars[:, i] = cp.asnumpy(d_res)
                    _gpu_used = True
        except Exception as e:
            log_throttle(_module_logger, "pairs_setup_gpu_unary", logging.WARNING, "GPU unary-transform application failed, falling through to CPU: %s", e)
            _gpu_used = False  # fall through to CPU
    if not _gpu_used:
        # Suppress unary-transform NaN/inf RuntimeWarnings
        # (eg ``overflow in exp``, ``divide by zero in
        # log``). The downstream nan_to_num + MI-gate
        # already filter pathological rows; the bare
        # numpy emit only spams stderr.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            transformed_vars[:, i] = tr_func(vals)


def _materialise_one_unary(var, tr_name, tr_func, vals, transformed_vars, i, key, _prewarp_spec_by_var, _gate_med_median_by_var,
                           vars_transformations, gpu_compatible_unary_names, logger, cols, _operand_col_specs, deferred=None) -> bool:
    """Apply one unary transform to an operand column into ``transformed_vars[:, i]``; True when the column was written (or, for a plain float unary the device table
    rebuilds, recorded in ``deferred`` to be copied back from it)."""
    from mlframe.feature_selection.filters.hermite_fe import apply_operand_prewarp

    try:
        if tr_name == _PREWARP_UNARY:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                transformed_vars[:, i] = apply_operand_prewarp(vals, _prewarp_spec_by_var[var])
        elif tr_name == _GATE_MED_UNARY:
            transformed_vars[:, i] = _gate_med_apply(vals, _gate_med_median_by_var[var])
        elif "poly_" in tr_name:
            # Unbounded hermval tails can overflow; suppress the resulting RuntimeWarnings,
            # matching every sibling unary branch here (prewarp above, plain-unary below).
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                transformed_vars[:, i] = hermval(vals, c=tr_func)
        elif deferred is not None and tr_name in BATCH_UNARY_NAMES and np.issubdtype(np.asarray(vals).dtype, np.floating):
            deferred[i] = (vals, tr_func)
        else:
            _apply_plain_unary(tr_name, tr_func, vals, transformed_vars, i, gpu_compatible_unary_names)
    except Exception as e:
        # ``np.isnan`` / ``np.isinf`` / ``np.nanmin`` only work on float dtypes. When ``vals`` is object/string (e.g. a polars Utf8 cat column not encoded
        # before reaching FE), calling them inside the error-log formatter itself raises - masking the real transformation error and aborting MRMR
        # entirely. Compute numeric-only diagnostics conditionally.
        if np.issubdtype(vals.dtype, np.floating):
            # An ALL-NaN column reaches here legitimately (it is meant to be skipped silently), and
            # ``np.nanmin`` on it emits "All-NaN slice encountered" - the diagnostic would leak a
            # warning out of a handler whose whole job is to stay quiet. Report the emptiness instead.
            _n_nan = int(np.isnan(vals).sum())
            _nanmin = "all-NaN" if _n_nan == vals.size else np.nanmin(vals)
            _diag = f", isnan={_n_nan}, " f"isinf={np.isinf(vals).sum()}, nanmin={_nanmin}"
        else:
            _diag = f", dtype={vals.dtype} (numeric diagnostics skipped)"
        log_throttle(
            logger,
            "pairs_setup_unary_transform_error",
            logging.ERROR,
            "Error when performing %s on array %s, var=%s: %s%s", tr_name, vals[:5], cols[var], e, _diag,
        )
        return False
    else:
        vars_transformations[key] = i
        if _operand_col_specs is not None:
            # GPU-resident operand table. A PLAIN unary is GPU-built via _unary_apply from the
            # resident raw (``vals``). PREWARP (R1) is GPU-APPLIED on the device
            # from the resident raw + its stored spec via _gpu_apply_prewarp (no host-column
            # H2D); the builder falls back to the host copy for any unported basis. gate_med /
            # hermite-poly remain host-copied (raw_vals=None) -> not yet ported.
            _is_plain = tr_name != _PREWARP_UNARY and tr_name != _GATE_MED_UNARY and "poly_" not in tr_name
            _payload = None
            _raw_for_spec = vals if _is_plain else None
            if tr_name == _PREWARP_UNARY:
                _spec = _prewarp_spec_by_var.get(var)
                if _spec is not None:
                    _payload = {"kind": "prewarp", "spec": _spec}
                    _raw_for_spec = vals
            _operand_col_specs.append((i, _raw_for_spec, tr_name, _payload))
        return True


def _materialise_pair_operands(prospective_pairs, _extval_raw_col, _unary_names_eff, unary_transformations, _prewarp_spec_by_var, _gate_med_median_by_var, vars_transformations, transformed_vars, i, gpu_compatible_unary_names, logger, cols, _operand_col_specs, deferred=None):
    """Materialise the unary-transformed operand arrays of the prospective pairs."""
    for raw_vars_pair, _pair_mi in prospective_pairs.keys():
        for var in raw_vars_pair:
            # Q8: SHARED {var: raw-ndarray} memo. This main unary-materialise
            # loop iterates over (pair, var); a var shared across prospective pairs was
            # previously re-extracted via ``X.iloc[...].values`` once per occurrence. Reading
            # the shared ``_extval_raw_col`` memo (same Polars/pandas extract: ``X[:, idx].to_numpy()``
            # / ``X.iloc[:, idx].values``) extracts each distinct var ONCE. Bit-identical raw values.
            #
            # ENGINEERED-OPERAND FEED-FORWARD: ``_extval_raw_col`` now also
            # resolves engineered operands (var not in ``original_cols``) by NAME from the
            # augmented frame, so a step-k>1 ``(eng_i, eng_j)`` pair materialises a real
            # composite candidate. It returns ``None`` only when the var resolves to neither
            # a raw position nor an augmented-frame column (a temp / dropped index); skip
            # silently in that case rather than KeyError out of the whole FE block.
            vals = _extval_raw_col(var)
            if vals is None:
                continue
            for tr_name in _unary_names_eff:
                tr_func = unary_transformations.get(tr_name)
                key = (var, tr_name)
                # Per-operand learned pre-warp: the joint ALS spec was pre-fit
                # above (per pair). When the var has no usable spec (solve failed
                # / non-polynomial basis) the pseudo-unary is simply not
                # registered and the search proceeds with the real unaries only.
                # The fitted spec is stashed for survivor recipe construction
                # (leak-safe replay from coeffs alone).
                if tr_name == _PREWARP_UNARY:
                    if _prewarp_spec_by_var.get(var) is None:
                        continue
                # Median-gate pseudo-unary: skip vars with no fitted median (no
                # variance / not in original_cols). The fitted float is stashed
                # in ``_gate_med_median_by_var`` for survivor recipe construction
                # (leak-safe replay from the stored median alone).
                if tr_name == _GATE_MED_UNARY:
                    if var not in _gate_med_median_by_var:
                        continue
                if key not in vars_transformations:
                    if _materialise_one_unary(var, tr_name, tr_func, vals, transformed_vars, i, key, _prewarp_spec_by_var,
                                              _gate_med_median_by_var, vars_transformations, gpu_compatible_unary_names, logger, cols,
                                              _operand_col_specs, deferred):
                        i += 1
