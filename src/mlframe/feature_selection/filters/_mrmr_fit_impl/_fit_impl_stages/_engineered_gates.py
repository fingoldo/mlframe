"""Accuracy and second-pass CMI gates applied to engineered columns in ``_fit_impl``."""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

# --- imports (managed) ---
import numpy as np
from numba import njit
import pandas as pd
from mlframe.feature_selection.filters._mrmr_fit_impl._fe_roster_attrs import drop_from_fe_rosters
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_core import logger
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

# --- end imports ---


def _second_pass_cmi_gate(self, X, _y_np, recipes, verbose):
    """Tier-2 unified second-pass CMI gate over every engineered column (catches cross-family near-duplicates the rank dedup misses)."""
    if bool(getattr(self, "fe_unified_second_pass_gate", False)) and isinstance(X, pd.DataFrame):
        try:
            _eng_now = [c for c in (list(self.hybrid_orth_features_ or []) + list(self.mi_greedy_features_ or [])) if c in X.columns]
            # Order-preserving unique.
            _seen_u: set[str] = set()
            _eng_now = [c for c in _eng_now if not (c in _seen_u or _seen_u.add(c))]  # type: ignore[func-returns-value]  # intentional order-preserving-dedup idiom: set.add()'s None return is used as the falsy side of `or`
            if len(_eng_now) >= 2:
                from mlframe.feature_selection.filters._unified_fe_gate import unified_second_pass_gate

                _eng_now_set = set(_eng_now)
                _raw_cols_u = [c for c in X.columns if c not in _eng_now_set]
                _y_for_u = _y_np
                _keep_u = set(
                    unified_second_pass_gate(
                        X,
                        _y_for_u,
                        raw_cols=_raw_cols_u,
                        engineered_cols=_eng_now,
                        max_keep=getattr(self, "fe_unified_second_pass_max_keep", None),
                        min_cmi_gain=float(getattr(self, "fe_unified_second_pass_min_gain", 0.005)),
                    )
                )
                _eng_drop_u = set(_eng_now) - _keep_u
                if _eng_drop_u:
                    X = X.drop(columns=list(_eng_drop_u))
                    drop_from_fe_rosters(self, _eng_drop_u)
                    # Private hinge / adaptive-fourier protection rosters are not in the public-roster loop above; prune them explicitly so a second-pass-dropped leg is not re-added
                    # by its protection.
                    self._hinge_features_ = [c for c in (getattr(self, "_hinge_features_", None) or []) if c not in _eng_drop_u]
                    self._adaptive_fourier_features_ = [c for c in (getattr(self, "_adaptive_fourier_features_", None) or []) if c not in _eng_drop_u]
                    for _pre in (
                        recipes.hybrid_orth,
                        recipes.mi_greedy,
                        recipes.kfold_te,
                        recipes.count_enc,
                        recipes.freq_enc,
                        recipes.cat_num,
                        recipes.miss_ind,
                        recipes.miss_cnt,
                        recipes.miss_pat,
                        recipes.ratio,
                        recipes.log_ratio,
                        recipes.grouped_delta,
                        recipes.lagged_diff,
                        recipes.grouped_agg,
                        recipes.composite_group_agg,
                        recipes.grouped_quantile,
                        recipes.cat_pair,
                        recipes.cat_triple,
                        recipes.numeric_decompose,
                        recipes.modular,
                        recipes.pairwise_modular,
                        recipes.integer_lattice,
                        recipes.row_argmax,
                        recipes.conditional_gate,
                        recipes.group_distance,
                        recipes.rare_category,
                        recipes.conditional_residual,
                        recipes.conditional_dispersion,
                        recipes.wavelet,
                        recipes.rankgauss,
                        recipes.temporal_agg,
                        recipes.conditional_quantile_rank,
                        recipes.ordinal_pattern,
                        recipes.random_fourier,
                        recipes.sir_direction,
                        recipes.lof,
                        recipes.mahalanobis_density,
                        recipes.offset_product,
                        recipes.oof_warp,
                        recipes.row_stat,
                    ):
                        for _c in list(_pre.keys()):
                            if _c in _eng_drop_u:
                                _pre.pop(_c, None)
                    if verbose:
                        logger.info(
                            "MRMR.fit unified second-pass CMI gate: pruned %d cross-mechanism redundant engineered column(s): %s",
                            len(_eng_drop_u),
                            sorted(_eng_drop_u),
                        )
        except Exception as _u_exc:
            logger.warning(
                "MRMR.fit unified_second_pass_gate raised %s: %s; continuing without the Tier-2 cross-mechanism gate.",
                type(_u_exc).__name__,
                _u_exc,
            )
    return X


_BATCH_PROBE_ROWS = 5000
"""Rows of the accuracy gate's probe draw (the ``max_probe_n`` default of ``keep_engineered_over_source``)."""


#: Engineered candidates replayed together by the prefetch pool before the gate reads them.
_PREFETCH_CHUNK = 32


@njit(cache=True, nogil=True)
def _draw_rows_and_nonfinite_njit(full: np.ndarray, draw: np.ndarray) -> tuple:
    """``(full[draw], count of NaN/+-Inf entries of full)`` in one pass each, without the boolean temporary; nogil so the cut pool runs columns in parallel."""
    bad = 0
    for i in range(full.size):
        v = full[i]
        if not (v - v == 0.0):
            bad += 1
    out = np.empty(draw.size, full.dtype)
    for j in range(draw.size):
        out[j] = full[draw[j]]
    return out, bad


def _gate_col_arr(X, _name):
    """Fetch column ``_name`` from ``X`` as a 1-D array for the held-out linear-probe accuracy gate (unwraps a duplicate-label DataFrame slice to its first column)."""
    _v = X[_name]
    if isinstance(_v, pd.DataFrame):
        _v = _v.iloc[:, 0]
    return np.asarray(_v.to_numpy(), dtype=_crit_np_dtype())


def _resolve_gate_columns(X, recipes, candidates, hybrid_set, adaptive_set):
    """Map each orth engineered column to its single raw source; flag the adaptive-Fourier / chirp columns."""
    gate_cols: list[tuple[str, str, bool]] = []
    for _gc in list(candidates):
        if _gc not in X.columns:
            continue
        _rec = recipes.hybrid_orth.get(_gc)
        # No hybrid-orth recipe => not an orth_* engineered column (missingness / TE / count / etc.): exempt.
        _src_names = tuple(getattr(_rec, "src_names", ()) or ()) if _rec is not None else ()
        if len(_src_names) != 1:
            continue
        _src = _src_names[0]
        if _src not in X.columns or _src in hybrid_set:
            continue
        _is_fourier = (_gc in adaptive_set) or (str(getattr(_rec, "kind", "")) == "orth_fourier")
        gate_cols.append((_gc, _src, _is_fourier))
    return gate_cols


def _gate_base_columns(X, gate_cols, y, seed):
    """Pass 1: keep a non-Fourier engineered column only if it beats its raw source on the held-out probe.

    Returns the surviving base columns keyed by raw source (the siblings pass 2 conditions on) and the dropped names.
    """
    from mlframe.feature_selection.filters._fe_accuracy_gate import _FE_UPLIFT_MIN, keep_engineered_over_source

    surviving_by_src: dict[str, list[str]] = {}
    dropped: list[str] = []
    base_cols = [(_gc, _src) for _gc, _src, _is_fourier in gate_cols if not _is_fourier]

    # One batched device pass decides the candidates whose probe is the shared-rows, shared-folds Newton fit (the gate was 65 thread-seconds at 1000 columns, the largest host block of the
    # fit); a candidate the batch does not cover comes back NaN and is probed below exactly as before. See _fe_accuracy_gate_batched. ``_use_device`` is the KTC-dispatched choice (CUDA.md
    # section 4), not a hard-coded candidate-count threshold.
    _batched = None
    from mlframe.feature_selection.filters._fe_accuracy_gate_batched import _use_device

    if _use_device(len(base_cols)):
        from mlframe.feature_selection.filters._fe_accuracy_gate_batched import batched_uplifts_for_pairs

        # The probe reads one seeded draw of at most ``max_probe_n`` rows (``keep_engineered_over_source``); the draw is made here, once, and each column is cut to it as it is read, so no
        # full-row copy of the K candidates is held at once (2.9 GB at 1M rows x 715 columns). The missingness rule needs the full column's finite share, taken before the cut.
        _probe_n = _BATCH_PROBE_ROWS
        _n_rows = len(X)
        _draw = np.random.default_rng(seed).choice(_n_rows, _probe_n, replace=False) if _n_rows > _probe_n else None
        _cut: dict[str, tuple] = {}
        from mlframe.feature_selection.filters._lazy_engineered import prefetch_columns

        def _cut_column(name: str) -> tuple:
            """``(rows of the draw, share of non-finite entries over all rows)`` of one column, memoised by name (a source feeds many candidates)."""
            if name not in _cut:
                _full = _gate_col_arr(X, name)
                if _draw is None:
                    _cut[name] = (_full, float((_full.size - np.count_nonzero(np.isfinite(_full))) / max(1, _full.size)))
                else:
                    _rows, _bad = _draw_rows_and_nonfinite_njit(np.ascontiguousarray(_full), _draw)
                    _cut[name] = (_rows, float(_bad / max(1, _full.size)))
            return _cut[name]

        from concurrent.futures import ThreadPoolExecutor

        from mlframe.feature_selection.filters._adaptive_nbins import _resolve_edge_jobs

        # the engineered candidates are replayed by a pool a chunk ahead of their reading (800 columns one by one were 12 s of one core), and each chunk is cut to the draw on the same number of threads (a pass over the
        # full column for its non-finite share and a gather of the draw: numpy releases the GIL in both, and a source met twice is cut twice at worst, to the same values)
        _cut_jobs = _resolve_edge_jobs(None, len(base_cols))
        with ThreadPoolExecutor(max_workers=max(1, _cut_jobs), thread_name_prefix="gate_cut") as _cut_pool:
            for _start in range(0, len(base_cols), _PREFETCH_CHUNK):
                _chunk = base_cols[_start : _start + _PREFETCH_CHUNK]
                prefetch_columns(X, [_gc for _gc, _src in _chunk])
                list(_cut_pool.map(_cut_column, [_name for _pair in _chunk for _name in _pair]))
        _srcs = [_cut_column(_src)[0] for _gc, _src in base_cols]
        _engs = [_cut_column(_gc)[0] for _gc, _src in base_cols]
        _mnar = [_cut_column(_src)[1] > 0.02 for _gc, _src in base_cols]  # the gate's missingness fail-closed rule decides these without a probe
        _batched = batched_uplifts_for_pairs(
            _srcs, _engs, [_src for _gc, _src in base_cols], y, seed=seed, max_probe_n=_probe_n, cut_rows=_draw if _draw is not None else np.arange(_n_rows)
        )

    def _keep(item: tuple) -> bool:
        """The probe of one candidate; candidates are independent (each fold fit is deterministic and the baseline memo is lock-protected)."""
        _gc, _src = item
        return bool(keep_engineered_over_source(_gate_col_arr(X, _src), _gate_col_arr(X, _gc), y, seed=seed))

    def _keep_at(pos: int) -> bool:
        """The decision for candidate ``pos``: the batched uplift when it covered that candidate, else its own host probe."""
        if _batched is not None and not _mnar[pos] and np.isfinite(_batched[pos]):
            return bool(_batched[pos] >= _FE_UPLIFT_MIN)
        return _keep(base_cols[pos])

    # The first candidate runs on this thread so numba compiles once; the rest are probed on a pool (numpy / BLAS release the GIL, the AUC kernel is entered one thread at a time).
    from concurrent.futures import ThreadPoolExecutor

    from mlframe.feature_selection.filters._adaptive_nbins import _resolve_edge_jobs

    jobs = _resolve_edge_jobs(None, len(base_cols))
    if jobs > 1 and len(base_cols) > 1:
        first = _keep_at(0)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            decisions = [first, *pool.map(_keep_at, range(1, len(base_cols)))]
    else:
        decisions = [_keep_at(pos) for pos in range(len(base_cols))]
    for (_gc, _src), keep in zip(base_cols, decisions):
        if keep:
            surviving_by_src.setdefault(_src, []).append(_gc)
        else:
            dropped.append(_gc)
    return surviving_by_src, dropped


def _batched_fourier_uplifts(X, fourier_cols, surviving_by_src, y, seed, groups, classification) -> dict:
    """``{column: uplift}`` of the Fourier / chirp candidates the batched device probe decides; the rest (and every candidate when the batch
    does not apply: groups, a non-binary target, the kernel-tuning cache picking the host) are probed one by one as before.

    Each candidate's design is its raw source plus that source's surviving base siblings, on the probe's own seeded draw of the rows."""
    if groups is not None or not classification or len(fourier_cols) == 0:
        return {}
    from mlframe.feature_selection.filters._fe_accuracy_gate_batched import _use_device, batched_enabled

    if not batched_enabled() or not _use_device(len(fourier_cols)):
        return {}
    from mlframe.feature_selection.filters._fe_accuracy_gate_batched import batched_conditional_uplifts

    n = len(X)
    rows = np.random.default_rng(seed).choice(n, _BATCH_PROBE_ROWS, replace=False) if n > _BATCH_PROBE_ROWS else np.arange(n)  # the per-column probe's draw
    cut: dict[str, np.ndarray] = {}

    def _rows_of(name: str) -> np.ndarray:
        """The drawn rows of one column, memoised by name (a source and its siblings feed several candidates)."""
        if name not in cut:
            cut[name] = np.ascontiguousarray(_gate_col_arr(X, name)[rows])
        return cut[name]

    design_of: dict[tuple, int] = {}
    designs: list[list[np.ndarray]] = []
    base_of: list[int] = []
    for _gc, _src in fourier_cols:
        key = (_src, *surviving_by_src.get(_src, []))
        if key not in design_of:
            design_of[key] = len(designs)
            designs.append([_rows_of(name) for name in key])
        base_of.append(design_of[key])
    got = batched_conditional_uplifts(designs, [_rows_of(_gc) for _gc, _src in fourier_cols], base_of, y, rows, seed=seed)
    if got is None:
        return {}
    return {_gc: float(u) for (_gc, _src), u in zip(fourier_cols, got) if np.isfinite(u)}


def _fourier_subsumes_siblings(X, gc, src, sibs, y, seed, groups, classification) -> bool:
    """Whether a Fourier / chirp column that adds nothing over its source plus the surviving siblings ``sibs`` carries their signal itself.

    It does when the siblings add less than the floor over [source, Fourier] and the Fourier alone lifts the source more than each
    sibling alone, by the uplift floor (a cosine that ranks the rows as the He2 of a quadratic does ties it, and is still dropped). Several partial approximations can jointly mimic one exact column (a tanh-Legendre cubic and a Hermite cubic of a full
    sine period); the conditional probe alone then keeps the approximations and drops the column, and the screen later drops the approximations
    too, so the signal leaves the fit. Probed on the forward probe's own draw of at most 5000 rows.
    """
    from mlframe.feature_selection.filters._fe_accuracy_gate import _FE_UPLIFT_MIN, measure_feature_uplift

    src_arr = _gate_col_arr(X, src)
    eng = _gate_col_arr(X, gc)
    sib_mat = stack_columns([_gate_col_arr(X, b) for b in sibs])
    y_arr = np.asarray(y)
    rows = np.random.default_rng(seed).choice(src_arr.shape[0], 5000, replace=False) if src_arr.shape[0] > 5000 else slice(None)
    g = groups[rows] if groups is not None else None
    src_arr, eng, sib_mat, y_arr = src_arr[rows], eng[rows], sib_mat[rows], y_arr[rows]

    def _uplift(base, extra):
        """Held-out uplift of ``extra`` over ``base`` on the drawn rows."""
        return measure_feature_uplift(base, extra, y_arr, classification=classification, seed=seed, groups=g)

    sibs_over_fourier = _uplift(stack_columns([src_arr, eng]), sib_mat)
    if sibs_over_fourier is None or sibs_over_fourier >= _FE_UPLIFT_MIN:
        return False
    fourier_alone = _uplift(src_arr, eng)
    if fourier_alone is None:
        return False
    for j in range(sib_mat.shape[1]):  # each sibling alone: the screen weighs one column at a time, so the Fourier must beat every single one, by the floor (a tie keeps the sibling)
        sib_alone = _uplift(src_arr, sib_mat[:, j])
        if sib_alone is None or fourier_alone - sib_alone < _FE_UPLIFT_MIN:
            return False
    return True


def _gate_fourier_columns(X, gate_cols, surviving_by_src, y, seed, groups, classification):
    """Pass 2: gate each adaptive-Fourier / chirp column on the uplift over its raw source plus that source's surviving base siblings.

    A Fourier redundant with a He2 sibling (both encode x**2) adds ~0 here and is dropped; a genuine oscillation no polynomial sibling captures clears the floor and is kept.
    A Fourier that adds nothing only because its siblings jointly approximate it, while it subsumes them, is kept (``_fourier_subsumes_siblings``).
    MNAR fail-closed first (the probe drops NaN rows).
    """
    from mlframe.feature_selection.filters._fe_accuracy_gate import _FE_UPLIFT_MIN, measure_feature_uplift

    fourier_cols = [(_gc, _src) for _gc, _src, _is_fourier in gate_cols if _is_fourier]
    batched = _batched_fourier_uplifts(X, fourier_cols, surviving_by_src, y, seed, groups, classification)

    def _dropped_name(item: tuple) -> "str | None":
        """The probe of one Fourier / chirp column: its name when it is dropped, else ``None`` (columns are independent: each probe has its own subsample, drawn from the fixed seed)."""
        _gc, _src = item
        _src_arr = _gate_col_arr(X, _src)
        if float(np.mean(~np.isfinite(_src_arr))) > 0.02:
            return str(_gc)
        _drop = _conditional_drop(item)
        _sibs = surviving_by_src.get(_src, [])
        if _drop is not None and _sibs and _fourier_subsumes_siblings(X, _gc, _src, _sibs, y, seed, groups, classification):
            return None
        return _drop

    def _conditional_drop(item: tuple) -> "str | None":
        """The forward probe: the column's name when it adds less than the floor over its source plus the surviving siblings, else ``None``."""
        _gc, _src = item
        _src_arr = _gate_col_arr(X, _src)
        if _gc in batched:  # decided by the batched device probe on the same rows and folds
            return _gc if batched[_gc] < _FE_UPLIFT_MIN else None
        _base_sibs = surviving_by_src.get(_src, [])
        _base_mat = stack_columns([_src_arr] + [_gate_col_arr(X, _b) for _b in _base_sibs])
        _eng_arr = _gate_col_arr(X, _gc)
        _n = _base_mat.shape[0]
        if _n > 5000:
            _rng_g = np.random.default_rng(seed)
            _idx_g = _rng_g.choice(_n, 5000, replace=False)
            _base_probe, _eng_probe, _y_probe = _base_mat[_idx_g], _eng_arr[_idx_g], y[_idx_g]
            _g_probe = groups[_idx_g] if groups is not None else None
        else:
            _base_probe, _eng_probe, _y_probe = _base_mat, _eng_arr, y
            _g_probe = groups
        _cond_uplift = measure_feature_uplift(
            _base_probe,
            _eng_probe,
            _y_probe,
            classification=classification,
            seed=seed,
            groups=_g_probe,
        )
        # Fail-open: None == probe could not measure (degenerate / exception); keep the candidate rather than silently dropping it. Only a genuine MEASURED sub-threshold
        # uplift evicts.
        return _gc if (_cond_uplift is not None and _cond_uplift < _FE_UPLIFT_MIN) else None

    from mlframe.feature_selection.filters._edge_pool import map_on_edge_pool

    # The first column runs on this thread so the numba kernels compile once, then the rest on the edge-jobs pool; the names are folded in column order.
    first = [_dropped_name(fourier_cols[0])] if fourier_cols else []
    rest = map_on_edge_pool(_dropped_name, fourier_cols[1:], min_items=3)
    dropped = [name for name in [*first, *rest] if name is not None]
    return dropped


def _apply_gate_drops(self, X, recipes, gate_drop, verbose):
    """Remove the gated columns from ``X``, the fit's engineered rosters, the hinge roster and the recipe registry."""
    gate_drop_set = set(gate_drop)
    X = X.drop(columns=[c for c in gate_drop if c in X.columns])
    from mlframe.feature_selection.filters._mrmr_fit_impl._fe_roster_attrs import record_hybrid_orth_candidates

    record_hybrid_orth_candidates(self)  # a hybrid-orth column this gate drops stays visible as a candidate
    self.hybrid_orth_features_ = [c for c in (self.hybrid_orth_features_ or []) if c not in gate_drop_set]
    self._adaptive_fourier_features_ = [c for c in (getattr(self, "_adaptive_fourier_features_", None) or []) if c not in gate_drop_set]
    # Mirror the cleanup for hinge legs: a hinge the accuracy gate drops (no held-out uplift over its raw source) must NOT be re-added by the HINGE-PROTECTION block,
    # so prune it here too.
    self._hinge_features_ = [c for c in (getattr(self, "_hinge_features_", None) or []) if c not in gate_drop_set]
    gate_dropped = getattr(self, "_gate_dropped_recipes_", None)
    if gate_dropped is None:
        gate_dropped = self._gate_dropped_recipes_ = {}
    for _c in list(recipes.hybrid_orth.keys()):
        if _c in gate_drop_set:
            gate_dropped[_c] = recipes.hybrid_orth.pop(_c)
    if verbose:
        logger.info(
            "MRMR.fit accuracy gate: dropped %d engineered column(s) adding no held-out uplift over their raw source (or MNAR source): %s",
            len(gate_drop),
            sorted(gate_drop),
        )
    return X


@fe_timed("stage:accuracy_gate")
def _gate_engineered_accuracy(self, X, recipes, _y_np, verbose, groups=None):
    """Accuracy gate: drop an engineered column that adds no held-out linear-probe uplift over its raw source."""
    if bool(getattr(self, "fe_accuracy_gate", True)) and isinstance(X, pd.DataFrame) and (self.hybrid_orth_features_ or []) and recipes.hybrid_orth:
        try:
            from mlframe.feature_selection.filters._fe_accuracy_gate import infer_classification

            _y_for_gate = _y_np
            _gate_groups = np.asarray(groups).ravel() if groups is not None and len(groups) == len(_y_np) else None
            _gate_seed = int(getattr(self, "random_seed", 0) or 0)
            _gate_classif = infer_classification(_y_for_gate)
            _hybrid_set_now = set(self.hybrid_orth_features_ or [])
            _adaptive_set_now = set(getattr(self, "_adaptive_fourier_features_", None) or [])
            # Resolve each engineered column to its single raw source; split into the polynomial/base columns and the adaptive-Fourier/chirp columns (the latter are gated CONDITIONALLY
            # against their surviving base siblings, since a Fourier of x captures the SAME x**2 signal as its He2 sibling and must not dilute the support when the He2 already carries it).
            _gate_cols = _resolve_gate_columns(X, recipes, self.hybrid_orth_features_ or [], _hybrid_set_now, _adaptive_set_now)
            _surviving_base_by_src, _gate_drop = _gate_base_columns(X, _gate_cols, _y_for_gate, _gate_seed)
            _gate_drop = _gate_drop + _gate_fourier_columns(X, _gate_cols, _surviving_base_by_src, _y_for_gate, _gate_seed, _gate_groups, _gate_classif)
            if _gate_drop:
                X = _apply_gate_drops(self, X, recipes, _gate_drop, verbose)
        except Exception as _gate_exc:
            logger.warning(
                "MRMR.fit accuracy gate raised %s: %s; continuing without the accuracy gate (engineered columns kept).",
                type(_gate_exc).__name__,
                _gate_exc,
            )
    return X
