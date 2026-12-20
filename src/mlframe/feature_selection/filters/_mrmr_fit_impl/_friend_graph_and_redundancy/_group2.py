"""Sibling of ``_friend_graph_and_redundancy/__init__.py`` (the sub-split of ``_fit_impl_core.py``'s
friend-graph-and-redundancy post-screen block, itself further split for the 1k-LOC module-size gate).

Holds passes: hinge-deferred-readd, orth-basis-protection. See the package ``__init__.py`` docstring for the full section this fans out from and the
``(selected_vars, cols, data, nbins)`` threading contract (all four are BOTH incoming parameters AND part of the return value -- mirrors the parent's own).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

import numpy as np
from mlframe._finite import all_finite
from mlframe.feature_selection.filters.discretization.shared import append_code_columns
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._lazy_host_codes import LazyHostCodes

from mlframe.feature_selection.cv_policy import get_cv_policy

from mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy._heldout_gate import (
    LazyHeldoutProbe,
    build_heldout_incr_probe,
    coerce_gate_target,
)
import pandas as pd

logger = logging.getLogger(__name__)


def _friend_graph_and_redundancy_passes_group2(
    self,
    *,
    X,
    classes_y,
    cols,
    data,
    nbins,
    target_indices,
    y,
    verbose,
    cached_MIs,
    engineered_recipes,
    _eng_continuous_snapshot,
    selected_vars,
    _effective_min_relevance_gain,
    _hinge_deferred_recipes,
    _hinge_deferred_values,
    _hybrid_orth_pre_recipes,
    _miss_ind_pre_recipes,
    _persisted_dcd_state,
    _y_np,
    fe_to_pandas,
    _fe_family_on,
):
    """Run the hinge-deferred-readd, orth-basis-protection pass(es) and return ``(selected_vars, cols, data, nbins)``.
    See the package docstring for the full section this carves out."""
    if _hinge_deferred_values and isinstance(X, pd.DataFrame):
        try:
            from ...mrmr import discretize_array

            _hinge_added_names = []
            _n_cols_before_hinge = len(cols)
            _new_hinge_codes = []
            _new_hinge_nbins = []
            for _hn, _vals in _hinge_deferred_values.items():
                if _hn in X.columns:
                    continue  # already present (defensive)
                _vals = np.asarray(_vals, dtype=_crit_np_dtype())
                if _vals.shape[0] != data.shape[0]:
                    continue
                _codes = discretize_array(
                    arr=_vals,
                    n_bins=self.quantization_nbins,
                    method=self.quantization_method,
                    dtype=self.quantization_dtype,
                )
                _new_hinge_codes.append(np.asarray(_codes).reshape(-1, 1))
                _new_hinge_nbins.append(int(self.quantization_nbins))
                X[_hn] = _vals
                cols = [*cols, _hn]
                _hinge_added_names.append(_hn)
                _r = _hinge_deferred_recipes.get(_hn)
                if _r is not None:
                    _hybrid_orth_pre_recipes[_hn] = _r
                    engineered_recipes[_hn] = _r
            if _new_hinge_codes:
                data = append_code_columns(data, np.hstack(_new_hinge_codes))
                nbins = np.concatenate(
                    [
                        np.asarray(nbins),
                        np.asarray(_new_hinge_nbins, dtype=nbins.dtype),
                    ]
                )
                self.hybrid_orth_features_ = list(self.hybrid_orth_features_ or []) + list(_hinge_added_names)
                self._hinge_features_ = list(getattr(self, "_hinge_features_", None) or []) + list(_hinge_added_names)
                if verbose:
                    logger.info(
                        "MRMR.fit hinge change-point FE: materialised %d deferred " "leg(s) post-loop: %s",
                        len(_hinge_added_names),
                        _hinge_added_names[:8],
                    )
        except Exception as _h_mat_exc:
            logger.warning(
                "MRMR.fit hinge deferred materialisation raised %s: %s; " "continuing without hinge columns.",
                type(_h_mat_exc).__name__,
                _h_mat_exc,
            )

    # HINGE / CHANGE-POINT PROTECTION: re-add the held-out-tau-validated hinge legs the MRMR screen dropped. A single relu leg ``max(x-tau,0)`` is MONOTONE in x,
    # hence MI-INVARIANT by the data-processing inequality, and near-collinear with raw x - so the greedy MI screen drops it as redundant with its raw source, EXACTLY
    # as it drops a single adaptive Fourier leg (low marginal MI) and the clean missingness indicator (tied MI with its raw NaN-bin twin). But the hinge's value is
    # NOT marginal MI: it is the SECOND SLOPE it hands a downstream linear / shallow model (``[1, x, relu(x-tau)]`` fits a two-slope kink ``[1, x]`` cannot). The
    # generating stage already (a) detected the breakpoint, (b) HELD-OUT-validated it (2-segment beats 1-segment OOS R^2 on the %3 slice), and (c) admitted the leg
    # only on its held-out INCREMENTAL linear usability over raw x - so a candidate ``_hinge_features_`` name is a confirmed univariate win. Without this re-add,
    # default-on hinge would GENERATE-then-DROP every leg (wasted compute + the project's MI-vs-linear-usability rule violated, the same fix the adaptive-Fourier
    # protection block applies). TWO-PART SELF-LIMITING GATE (the legs were deferred + just materialised above, so neutral data adds zero cols): (1) the raw SOURCE
    # must have survived the screen (a hinge on a never-selected noise column is left out); (2) the leg must lift a HELD-OUT linear fit over the ALREADY-SELECTED
    # feature set PLUS the source + its degree-2 poly ``[src, src^2]`` - so a leg subsumed by a surviving pair composite (b/d on ``y=a**2/b+log(c)*sin(d)``) or a
    # smooth curve a quadratic already fits (``y=x^2``) adds ~0 and is rejected, while a genuine slope change with no competing composite clears the floor. Runs
    # BEFORE the ``selected_vars_names`` remap so the re-added index routes correctly; the recipe is in ``engineered_recipes`` -> transform() replays it
    # byte-for-byte.
    _hinge_feats = getattr(self, "_hinge_features_", None)
    selected_vars = _friend_graph_and_redundancy_passes_group2_part1(
        _hinge_feats, self, selected_vars, cols, _y_np, data, X, _eng_continuous_snapshot,
        {**_hybrid_orth_pre_recipes, **{k: v for k, v in engineered_recipes.items() if getattr(v, "kind", None) == "binned_numeric_agg"}}, _hinge_deferred_values, verbose,
        target_indices, nbins, _effective_min_relevance_gain, cached_MIs,
    )

    # CAT-FE FLOOR-DROP PROTECTION (Fix-C). The Westfall-Young maxT relevance floor (computed over the FULL widened candidate pool when many FE families are on)
    # routinely rises above the marginal binned-MI of a genuine categorical-FE encoding - a K-fold target encoding (``cat__te``), a count/frequency encoding, or a
    # cat-num residual (``price__resid_by__cat_region``) - so the greedy screen drops it after 2 features EVEN THOUGH it carries strong LINEAR usability to y (the
    # MI-vs-linear-usability gap, a recurring mlframe theme). The cat-num residual on the kitchen-sink frame has univariate corr ~0.27 / held-out R^2-incr ~0.06 over
    # the selected design yet is screened out, so downstream LogReg loses ~0.6% AUC. This is the SAME class of false-drop the raw-feature / orth-basis / hinge
    # protections already correct - but those iterate only over raw ``feature_names_in_`` / single-source orth bases / hinge legs, so an engineered cat-FE column
    # falls through every one of them. Mirror the raw protection here: KEEP the floor (sub-null noise stays rejected) and re-add a dropped cat-FE column IFF it lifts
    # a HELD-OUT linear fit over the already-selected design by >= the same R^2 floor. The cat-FE columns live as quantized codes in ``data[:, idx]`` (the continuous
    # snapshot is only populated by the fe_max_steps>0 path); the binned codes preserve the monotone/linear signal well enough for the usability test (a genuine
    # encoding lifts R^2 >> floor; a noise encoding ~0).

    return selected_vars, cols, data, nbins


def _friend_graph_and_redundancy_passes_group2_part1(
    _hinge_feats: Any, self: Any, selected_vars: Any, cols: Any, _y_np: Any, data: Any, X: Any, _eng_continuous_snapshot: Any, _hybrid_orth_pre_recipes: Any,
    _hinge_deferred_values: Any, verbose: Any, target_indices: Any, nbins: Any, _effective_min_relevance_gain: Any, cached_MIs: Any,
) -> Any:
    """Extracted block of ``_friend_graph_and_redundancy_passes_group2`` (part 1); returns the names the caller still uses."""
    # ``_heldout_incr_over_selected`` (defined below) is also the ORTH-BASIS UNIVARIATE PROTECTION block's sole held-out-uplift probe (see that block further down) -
    # it was originally written for the hinge protection only and the orth-basis block was added later, reusing the closure via ``locals()`` instead of its own copy.
    # That coupling means the closure - and therefore BOTH protections - silently never ran whenever ``fe_hinge_enable=False`` (the common "lightest config" preset:
    # no hinge legs are generated, so ``_hinge_feats`` is empty and this whole block was skipped), even though hybrid-orth univariate basis columns are independently
    # default-on and need the SAME protection. Gate on hybrid_orth_features_ too so the setup runs whenever either protection has candidates to consider; the
    # hinge-specific re-add loop below still runs ONLY when ``_hinge_feats`` is non-empty (see its own ``if _hinge_feats:`` guard). The orth-basis protection below
    # reuses the held-out gate defined inside this block; record whether it exists explicitly.
    _heldout_gate_ready = False
    _heldout_incr_over_selected: Any = None
    if (_hinge_feats or getattr(self, "hybrid_orth_features_", None)) and len(selected_vars):
        _cols_index = {c: i for i, c in enumerate(cols)}
        _sv_set = set(selected_vars)
        _sel_names_now = {cols[i] for i in selected_vars if 0 <= i < len(cols)}
        # SELECTED-SET INCREMENTAL-R^2 GATE (the principled self-limit). A hinge leg is admitted on its held-out linear usability over raw x in the FE stage, but on a
        # MULTI-SIGNAL frame the SELECTED pair composite may already capture the source's structure better than a univariate kink (e.g. on y=a**2/b+log(c)*sin(d) the
        # hinge fires on b / d, but div(sqr(a),abs(b)) / mul(log(c),sin(d)) subsume them). So the protection re-adds a leg ONLY when it lifts a held-out linear fit over
        # the ALREADY-SELECTED feature set - a leg whose value is subsumed by a surviving composite adds ~0 and is dropped (no spurious cols on multi-signal data), while
        # a genuine slope-change leg with no competing composite clears the floor (the hidden-champion win is kept). y is read only here at fit.
        _y_for_hinge_gate = coerce_gate_target(_y_np, data.shape[0])
        # Continuous values of the currently-selected columns -> the baseline design the leg must beat OOS.
        # built on its first call: the selected columns are read only when a hinge leg or an orth-basis column is actually tested
        _heldout_gate_ready = True
        _heldout_incr_over_selected = LazyHeldoutProbe(
            X=X,
            cols=cols,
            selected_vars=selected_vars,
            eng_continuous_snapshot=_eng_continuous_snapshot,
            y_gate=_y_for_hinge_gate,
            random_seed=getattr(self, "random_seed", 0),
            cv_policy=get_cv_policy(self),
        )

        if _hinge_feats:
            _HINGE_PROTECT_MIN_INCR_R2 = 0.003
            _readd_hinge = []
            _gated_legs: list = []  # (index, leg values, source values) of the legs the held-out gate decides
            for _hn in _hinge_feats:
                _idx = _cols_index.get(_hn)
                if _idx is None or _idx in _sv_set:
                    continue
                _rec_h = _hybrid_orth_pre_recipes.get(_hn)
                _src_h = tuple(getattr(_rec_h, "src_names", ()) or ())
                # Self-limit #1: a source must be resolvable at all (the leg's provenance exists). NOT gated on
                # "survived the MI screen": that screen runs at the relaxed (float32-under-MLFRAME_CRIT_DTYPE_RELAXED) criterion dtype, so a borderline-but-genuinely-informative
                # source can fail it on precision alone -- destroying a real signal one hop downstream (see test_f32_nameset_matches_f64's superset contract).
                # Self-limit #2 below is the honest, full-float64, held-out check for "is this source's leg real";
                # requiring screen-survival too was a redundant, precision-fragile proxy for the same thing.
                if not _src_h:
                    continue
                # Self-limit #2: the leg must lift a held-out linear fit OVER the
                # already-selected set + the source and its degree-2 poly (not subsumed by a surviving composite, and a genuine kink not a smooth curve a quadratic already fits).
                _leg_vals = _hinge_deferred_values.get(_hn)
                if _leg_vals is None and isinstance(X, pd.DataFrame) and _hn in X.columns:
                    _leg_vals = X[_hn].to_numpy()
                _src_vals_gate = None
                if isinstance(X, pd.DataFrame) and _src_h and _src_h[0] in X.columns:
                    _src_vals_gate = X[_src_h[0]].to_numpy()
                if _leg_vals is not None:
                    _gated_legs.append((_idx, _leg_vals, _src_vals_gate))
                    continue
                _readd_hinge.append(_idx)
                _sv_set.add(_idx)
            # Greedy over the gated legs: the strongest leg first, then each further leg judged over the selected set PLUS the legs already re-added. Judged one by
            # one against the same base, two legs of one source (``x__relu_lt2.6`` and ``x__relu_lt1.5``) each lift it and both came back, though either carries
            # what the other adds; the re-added legs are part of the surviving set the next leg must beat.
            if _gated_legs:
                _readd_hinge.extend(
                    _greedy_hinge_readds(_gated_legs, _heldout_incr_over_selected, _heldout_incr_over_selected.sel_value_cols, _y_for_hinge_gate, self, _HINGE_PROTECT_MIN_INCR_R2)
                )
            _sv_set.update(_readd_hinge)
            if _readd_hinge:
                selected_vars = list(selected_vars) + _readd_hinge
                if verbose:
                    logger.info(
                        "MRMR hinge change-point protection: re-added %d held-out-"
                        "validated hinge leg(s) the MI screen dropped (MI-invariant; "
                        "value is downstream linear usability): %s",
                        len(_readd_hinge),
                        [cols[i] for i in _readd_hinge],
                    )

    # ORTH-BASIS UNIVARIATE PROTECTION: re-add a single-source orthogonal-basis univariate column (``a__T2`` ~ a**2, ``a__He4`` ~ a Hermite degree-4, ...) the MRMR
    # screen dropped. Like a hinge leg, an orth basis column is a DETERMINISTIC function of ONE raw source, so the greedy MI screen drops it as redundant with that
    # raw source under the data-processing inequality - EVEN WHEN raw ``a`` carries ~0 linear/monotone signal about an even target (``exp(-a**2)`` / ``a**2``) and the
    # basis column carries the
    # whole recoverable nonlinearity (|corr| ~0.85). The basis value is downstream LINEAR usability, not
    # marginal MI (the same MI-vs-linear-usability rule the hinge / adaptive-Fourier protections enforce). The generating univariate-basis stage already uplift-gated
    # each column, so a candidate is a confirmed univariate win. SELF-LIMITING GATE mirrors the hinge block: (1) the raw source survived the screen (a basis on a
    # never-selected noise column is left out); (2) the basis lifts a HELD-OUT linear fit over the ALREADY-SELECTED feature set (which already contains the raw source
    # as a linear term) - so a basis subsumed by a surviving composite/raw adds ~0 and is rejected, while a genuine single-var nonlinearity the screen DPI-dropped
    # clears the floor. NO ``[src, src^2]`` smooth-curve term in the baseline (unlike the hinge gate): for the basis the curve IS the win, so adding ``src^2`` would
    # self-reject the very quadratic basis we want. Reuses ``_heldout_incr_over_selected`` with ``_src_vals=None``.
    _orth_feats = getattr(self, "hybrid_orth_features_", None)
    selected_vars = _orth_feature_heldout_gate_pass(
        _orth_feats,
        selected_vars,
        _heldout_gate_ready,
        cols,
        data,
        target_indices,
        nbins,
        _hybrid_orth_pre_recipes,
        _eng_continuous_snapshot,
        X,
        _heldout_incr_over_selected,
        verbose,
    )

    # RAW-FEATURE FLOOR-DROP PROTECTION (Fix-B). The Westfall-Young maxT relevance floor is computed over the FULL candidate pool; when the all-FE-on config widens
    # that pool to hundreds of (already FE-stage-gated) engineered columns, the per-shuffle MAX corrected MI inflates and the acceptance bar rises ABOVE a genuine raw
    # feature's true marginal MI - so a real linear signal (e.g. x1 ~ y at binned-MI 0.057, ~30x noise) is dropped from the screen entirely (confirmed root-cause of
    # test_biz_value_mrmr_underselection). LOWERING the floor would surface x1 but ALSO admit high-cardinality raw NOISE (a 50-level pure-noise categorical whose
    # finite-sample MI is inflated) - a regression. Instead, KEEP the floor (noise stays rejected) and re-add a raw feature the screen dropped IFF it lifts a HELD-OUT
    # linear fit over the already-selected design - the SAME MI-vs-linear-usability protection the hinge / orth-basis blocks use. A genuine linear/monotone raw signal
    # clears the lift; a high-card noise categorical (no held-out linear usability) does not, so it stays out. Conditioned on _y_for_hinge_gate (the held-out scorer);
    # no-op when it is None. Self-contained held-out scorer (the hinge block's _y_for_hinge_gate / _heldout_incr_over_selected only exist when hinge legs were
    # generated; this protection must run regardless). Baseline = intercept + the continuous values of the ALREADY-SELECTED columns (engineered from the snapshot, raw
    # from X), so a raw feature SUBSUMED by a selected composite adds ~0 and is NOT re-added (no raw-redundancy regression).
    selected_vars = _composite_subsumption_readd_pass(
        self, X, selected_vars, _y_np, data, cols, _eng_continuous_snapshot, _effective_min_relevance_gain, cached_MIs, verbose
    )
    return selected_vars


def _greedy_hinge_readds(legs: list, probe: Any, sel_value_cols: list, y_gate: Any, est: Any, floor: float) -> list:
    """Indices of the hinge legs ``legs`` (``(index, leg values, source values)``) to re-add, strongest first, each lifting the held-out fit over the selected
    design plus the legs re-added before it by at least ``floor``; ``probe`` is the held-out probe over the selected design alone."""
    picked: list = []
    base = list(sel_value_cols)
    rest = list(legs)
    while rest:
        gains = [probe(leg, src) for _idx, leg, src in rest]
        best = int(np.argmax(gains))
        if gains[best] < floor:
            break
        idx, leg, _src = rest.pop(best)
        picked.append(idx)
        if rest:  # the next leg must lift the fit over this one too
            base.append(np.asarray(leg, dtype=_crit_np_dtype()).ravel())
            probe = build_heldout_incr_probe(y_gate=y_gate, sel_value_cols=base, random_seed=getattr(est, "random_seed", 0), cv_policy=get_cv_policy(est))
    return picked


def _orth_protection_sources(_rec_o: Any) -> "tuple | None":
    """The source names of the recipe of an orth-basis column that the held-out protection considers: one source, or the two of a binned numeric aggregate (it reads a group and an aggregated column); ``None`` for
    any other arity and for a hinge leg (the hinge block above has made its keep/drop decision)."""
    if getattr(_rec_o, "kind", None) == "hinge_basis":
        return None
    _src_o = tuple(getattr(_rec_o, "src_names", ()) or ())
    _is_binagg = getattr(_rec_o, "kind", None) == "binned_numeric_agg"
    if len(_src_o) != 1 and not (_is_binagg and len(_src_o) == 2):
        return None
    return _src_o


#: From this many sources the significance probes of the protection pass run on a pool (a probe is one O(n) pass; 500 of them at 500000 rows were 6 s on one thread).
_PARALLEL_PROBE_MIN_SOURCES = 4


#: Source columns gathered per column-major block for the probes: the probe of a column of the row-major code matrix reads a cache line per row (7.1 ms at 100000 x 1127 int8 against 0.25 ms on a
#: column-major copy; 65 sources were 0.75 s of a 1000-column fit). A block of 64 int8 columns at 100000 rows is 6.4 MB.
_PROBE_BLOCK_SOURCES = 64


def _column_block(data: Any, take: list) -> "np.ndarray | None":
    """The columns ``take`` of the row-major code matrix ``data`` as a column-major copy, ``None`` when ``data`` is not a row-major 2-D array wider than the block (the probes then read it as it is)."""
    if not isinstance(data, np.ndarray) or data.ndim != 2 or not data.flags.c_contiguous or data.shape[1] <= len(take):
        return None
    return np.asfortranarray(data[:, np.asarray(take, dtype=np.intp)])


def _probe_on_block(src: str, *, block_index: dict, block: np.ndarray, block_tgt: tuple, block_nbins: np.ndarray, cache: dict) -> bool:
    """The probe of ``src`` on one column-major block (indices, target and bin counts remapped to the block)."""
    return _orth_source_is_signal_impl(src, block_index, block, block_tgt, block_nbins, cache)


def _probe_sources_on_blocks(sources: list, cols_index: dict, data: Any, target_indices: Any, nbins: Any, cache: dict, pool: Any) -> list:
    """Probe ``sources`` on column-major blocks of their columns and the target columns (the values do not depend on the layout or on the other columns: the probe reads the source column, the
    target columns and their bin counts, and its seed is not derived from the column index); the sources left over (no column, or ``data`` not a row-major array) are returned for the plain probe."""
    known = [s for s in sources if cols_index.get(s) is not None]
    try:
        tgt = [int(t) for t in target_indices]
    except TypeError as exc:  # a single target index or an unusual target spec: the plain probe reads it as given
        logger.debug("orth probe blocks not used: target indices %r are not a sequence (%s)", target_indices, exc)
        return list(sources)
    rest = [s for s in sources if cols_index.get(s) is None]
    nb = np.asarray(nbins)
    for b0 in range(0, len(known), _PROBE_BLOCK_SOURCES):
        chunk = known[b0 : b0 + _PROBE_BLOCK_SOURCES]
        take = list(dict.fromkeys([int(cols_index[s]) for s in chunk] + tgt))
        block = _column_block(data, take)
        if block is None:
            rest.extend(chunk)
            continue
        pos = {c: k for k, c in enumerate(take)}
        block_index = {s: pos[int(cols_index[s])] for s in chunk}
        block_tgt = tuple(pos[t] for t in tgt)
        block_nbins = nb[np.asarray(take, dtype=np.intp)]
        probe = functools.partial(_probe_on_block, block_index=block_index, block=block, block_tgt=block_tgt, block_nbins=block_nbins, cache=cache)
        list(pool.map(probe, chunk))
    return rest


def _probe_orth_sources_in_parallel(
    _orth_feats, _cols_index_o, _sv_set_o, _sel_names_o, _hybrid_orth_pre_recipes, _orth_source_is_signal, data: Any = None, target_indices: Any = None, nbins: Any = None, cache: "dict | None" = None
) -> None:
    """Run the significance probe of every source the protection pass below will ask about, on a thread pool, so the pass finds each answer in the probe's own per-source memo.

    The sources are the ones of the candidates that reach the probe (not already in the selection); a probe depends only on its source, the frame and the target, so the order it runs in changes no answer. The
    pass asks lazily and stops at the first source of a candidate that is significant, so a source the pass would never have asked about may be probed here; its answer is never read.
    Given ``data``, ``target_indices``, ``nbins`` and the memo ``cache``, the probes read column-major blocks of the sources (see ``_PROBE_BLOCK_SOURCES``).
    """
    _sources: dict = {}
    for _on in _orth_feats:
        _oidx = _cols_index_o.get(_on)
        if _oidx is None or _oidx in _sv_set_o:
            continue
        _src_o = _orth_protection_sources(_hybrid_orth_pre_recipes.get(_on))
        if _src_o is None or any(_s in _sel_names_o for _s in _src_o):
            continue
        for _s in _src_o:
            _sources[_s] = None
    if len(_sources) < _PARALLEL_PROBE_MIN_SOURCES:
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(8, len(_sources), os.cpu_count() or 2), thread_name_prefix="orth_probe") as pool:
        left = list(_sources)
        if cache is not None and data is not None and target_indices is not None and nbins is not None:
            left = _probe_sources_on_blocks(left, _cols_index_o, data, target_indices, nbins, cache, pool)
        list(pool.map(_orth_source_is_signal, left))


def _orth_feature_heldout_gate_pass(
    _orth_feats,
    selected_vars,
    _heldout_gate_ready,
    cols,
    data,
    target_indices,
    nbins,
    _hybrid_orth_pre_recipes,
    _eng_continuous_snapshot,
    X,
    _heldout_incr_over_selected,
    verbose,
):
    """Gate the orthogonal features on their held-out incremental gain over the selection."""
    if _orth_feats and len(selected_vars) and _heldout_gate_ready:
        _cols_index_o = {c: i for i, c in enumerate(cols)}
        _sv_set_o = set(selected_vars)
        _sel_names_o = {cols[i] for i in selected_vars if 0 <= i < len(cols)}
        _ORTH_PROTECT_MIN_INCR_R2 = (
            0.01  # wider than hinge 0.003: a genuine single-var basis lifts held-out R^2 by >>0.01 (~0.7 for exp(-a**2)); keeps noise-fit basis out
        )
        _orth_sig_cache: dict = {}  # per-source-name memo: the permutation-significance probe below is O(32 perms), reused across every basis sharing a source

        def _orth_source_is_signal(_src_name: str) -> bool:
            """Significance of the raw source column, with the captured frame, target and cache passed explicitly."""
            return _orth_source_is_signal_impl(_src_name, _cols_index_o, data, target_indices, nbins, _orth_sig_cache)

        _probe_orth_sources_in_parallel(
            _orth_feats, _cols_index_o, _sv_set_o, _sel_names_o, _hybrid_orth_pre_recipes, _orth_source_is_signal, data=data, target_indices=target_indices, nbins=nbins, cache=_orth_sig_cache
        )
        _readd_orth = []
        for _on in _orth_feats:
            _oidx = _cols_index_o.get(_on)
            if _oidx is None or _oidx in _sv_set_o:
                continue
            _rec_o = _hybrid_orth_pre_recipes.get(_on)
            # Hinge legs (``kind="hinge_basis"``) are routed through hybrid_orth_features_ too, but they have a DEDICATED protection block above that gates them against a
            # ``[src, src^2]`` baseline (the smooth-curve guard: a parabola is fit by src^2 so a kink adds ~0 and is rejected). This orth-basis block deliberately OMITS that
            # guard (for a curved basis the curve IS the win), so re-handling a hinge leg here would bypass the smooth-curve guard and re-add spurious legs on y=x^2 data.
            # Skip them - the Hinge block already made the correct keep/drop decision (guards a past regression).
            if getattr(_rec_o, "kind", None) == "hinge_basis":
                continue
            _src_o = _orth_protection_sources(_rec_o)
            # Self-limit #1: single-source basis whose raw source EITHER (a) already survived the screen
            # (the cheap, common-case fast path -- most bases' sources are already selected, so this never pays the permutation-test cost below), OR (b) independently clears
            # its own marginal-significance probe, mirroring EMIT-BOTH's own operand-significance check (_assign_support.py). A blanket drop of (a) -- requiring only a
            # resolvable source -- was tried and reverted: it let every single-source basis reach the (weaker, held-out-lift) self-limit #2 below regardless of whether the
            # source carried any real signal, which measurably (a) let 3/8 pure-noise columns' bases clear self-limit #2 by chance on a small held-out fold
            # (test_biz_val_suite_mrmr_ multiclass_excludes_noise) and (b) nearly doubled this fit's wall time by evaluating the expensive held-out-lift check for every basis
            # instead of only screen-survivors (test_all_ enabled_fit_under_30s). The permutation probe in (b) is the correct, honest replacement for the case the blanket
            # drop was actually trying to fix (a real source composite-subsumed out of selected_vars, e.g. x2 in the CMIM redundant-pool fixture) -- it costs O(32 perms) but
            # ONLY for the source-not-yet-selected case, not for every candidate. A binned numeric aggregate reads two columns (group, aggregated); each cell statistic is a
            # function of the group's bins, so the MI screen drops it behind the selected group column although the statistic (a V-shaped spread, a skew) is what a linear
            # model needs.
            if _src_o is None:
                continue
            if not any(_s in _sel_names_o for _s in _src_o) and not any(_orth_source_is_signal(_s) for _s in _src_o):
                continue
            _basis_vals = _eng_continuous_snapshot.get(_on)
            if _basis_vals is None and isinstance(X, pd.DataFrame) and _on in X.columns:
                _basis_vals = X[_on].to_numpy()
            if _basis_vals is None:
                continue
            # Self-limit #2: lifts a held-out linear fit over the already-selected design (raw source already
            # present there as a linear term) - not subsumed by a surviving composite/raw.
            if _heldout_incr_over_selected(_basis_vals, None) < _ORTH_PROTECT_MIN_INCR_R2:
                continue
            _readd_orth.append(_oidx)
            _sv_set_o.add(_oidx)
        if _readd_orth:
            selected_vars = list(selected_vars) + _readd_orth
            if verbose:
                logger.info(
                    "MRMR orth-basis univariate protection: re-added %d single-source basis column(s) the "
                    "MI screen DPI-dropped (value is downstream linear usability over the raw source): %s",
                    len(_readd_orth),
                    [cols[i] for i in _readd_orth],
                )
    return selected_vars


def _probe_target(y_np: Any, n_rows: int) -> "np.ndarray | None":
    """The target of the raw-protection probe as a finite float vector of ``n_rows`` values (class labels as their codes), or ``None`` (the pass is then off)."""
    try:
        raw = np.asarray(y_np).reshape(-1)
        if raw.dtype.kind in "biuf":
            values = raw.astype(np.float64)  # Intentional float64: held-out R^2 target of the probe (a statistic, not row data)
        else:
            # String / object class labels: their class codes, the target an integer-coded class y already gives this probe.
            values = np.unique(raw.astype(str), return_inverse=True)[1].astype(np.float64)  # Intentional float64: probe R^2 target
        if values.shape[0] == n_rows and all_finite(values):
            return values
    except Exception as exc:
        # WARNING, not DEBUG: this does not degrade the probe, it switches the whole raw-protection pass off, and a run where a raw
        # feature was never considered for re-add is indistinguishable downstream from one where it was considered and rejected.
        logger.warning("mrmr: y coercion for the raw-protection re-add probe failed; raw protection is DISABLED for this fit: %r", exc, exc_info=True)
    return None


def _finite_column(source: Any, n_rows: int) -> "np.ndarray | None":
    """``source`` (an array or a Series) as a finite criterion-dtype vector of ``n_rows`` values, or ``None`` when it is missing, non-numeric, of another length or not finite."""
    if source is None:
        return None
    try:
        if isinstance(source, LazyHostCodes):
            values = source.host_as(_crit_np_dtype()).reshape(-1)  # a lazy device column crosses once, in the criterion dtype, shared with the held-out gate
        else:
            values = np.asarray(source.to_numpy() if hasattr(source, "to_numpy") else source, dtype=_crit_np_dtype()).reshape(-1)
    except (TypeError, ValueError) as exc:
        logger.warning("_finite_column: source is not a numeric column, treated as missing: %s", exc)
        return None
    return values if values.shape[0] == n_rows and all_finite(values) else None


def _orth_source_is_signal_impl(
    _src_name: str,
    _cols_index_o: dict,
    data: np.ndarray,
    target_indices,
    nbins,
    _orth_sig_cache: dict,
) -> bool:
    """Permutation-significance test (32 perms) on the RAW source column, mirroring EMIT-BOTH's own operand-significance probe -- used ONLY as a cheap fallback when
    the source did NOT already survive the screen, so a basis on a genuinely-real-but-composite-subsumed source still gets a fair shot."""
    if _src_name in _orth_sig_cache:
        return bool(_orth_sig_cache[_src_name])
    _sig = True  # estimator error -> do not silently drop a possibly-genuine source
    _src_idx = _cols_index_o.get(_src_name)
    if _src_idx is not None:
        try:
            from mlframe.feature_selection.filters.permutation import mi_direct as _orth_mi_direct

            # was briefly tightened to npermutations=200/alpha=0.02 (6.25x the EMIT-BOTH default 32/0.05) on the theory this probe's coarse resolution let noise sources
            # through on test_biz_val_suite_mrmr_multiclass_excludes_noise. That theory did not survive direct testing -- swept npermutations 3->25 against the real fixture
            # with ZERO change in outcome, proving this probe was never the actual admission mechanism (the real cause was the core MI-relevance confirm-screen's floor, fixed
            # via a per-test min_relevance_gain_frac override, unrelated to this probe). Keeping the tightened value paid a real cost with no correctness benefit:
            # test_all_enabled_fit_under_30s regressed to 43-50s (30s budget) purely from this probe's 6.25x cost on fixtures that call it often. Reverted to the EMIT-BOTH
            # default (32/0.05).
            _r = _orth_mi_direct(
                data,
                x=(int(_src_idx),),
                y=target_indices,
                factors_nbins=nbins,
                npermutations=32,
                min_nonzero_confidence=0.0,
                return_null_mean=True,
                parallelism="none",
                prefer_gpu=False,
            )
            _sig = bool(float(_r[3]) < 0.05)  # p-value below alpha -> genuine marginal signal
        except Exception as e:
            logger.debug(
                "orth-basis source significance probe failed for %r (%s: %s) -- not silently dropping a possibly-genuine source",
                _src_name,
                type(e).__name__,
                e,
            )
    _orth_sig_cache[_src_name] = _sig
    return _sig


def _composite_subsumption_readd_pass(self, X, selected_vars, _y_np, data, cols, _eng_continuous_snapshot, _effective_min_relevance_gain, cached_MIs, verbose):
    """Re-add the raw features not subsumed by a selected composite."""
    if isinstance(X, pd.DataFrame) and len(selected_vars):
        _rp_y = _probe_target(_y_np, int(data.shape[0]))
        if _rp_y is not None:
            _RAW_PROTECT_MIN_INCR_R2 = 0.005  # genuine linear raw signal lifts held-out R^2 >> 0.005; noise ~0
            _rp_n = _rp_y.shape[0]
            # Seeded shuffle-then-stride (see the hinge-gate sibling comment above).
            # The held-out third follows the suite's CV policy (newest rows on temporal data, whole groups on grouped data), like the sibling protection passes.
            from ._heldout_gate import heldout_third_mask

            _rp_va = heldout_third_mask(_rp_n, int(getattr(self, "random_seed", 0) or 0), get_cv_policy(self))
            _rp_tr = ~_rp_va
            _rp_sel_names = {cols[i] for i in selected_vars if 0 <= i < len(cols)}
            _rp_base = [np.ones(_rp_n)]
            for _sn in dict.fromkeys(cols[i] for i in selected_vars if 0 <= i < len(cols)):
                _cv = _eng_continuous_snapshot.get(_sn)
                if _cv is None and _sn in X.columns:
                    _cv = X[_sn]
                _cv = _finite_column(_cv, _rp_n)  # a raw categorical/string selected column is not a numeric R^2 regressor
                if _cv is not None:
                    _rp_base.append(_cv)

            # The base design is factorised once and extended by one column per candidate (measured 20x faster than a fresh lstsq per
            # candidate at production shape: p~120, n_tr~53k, 109 candidates, 91s -> 4.5s); see ``heldout_r2_scorer``.
            from mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy._raw_protect_r2 import heldout_r2_scorer

            _rp_r2 = heldout_r2_scorer(_rp_base, _rp_y, _rp_tr, _rp_va)
            _rp_base_cur = list(_rp_base)  # grows with each accepted re-add so later candidates are judged against it
            del _rp_base

            if int(_rp_tr.sum()) >= 32 and int(_rp_va.sum()) >= 16:
                _rp_r2_base = _rp_r2(None)
                _cols_index_r = {c: i for i, c in enumerate(cols)}
                _sv_set_r = set(selected_vars)
                _readd_raw = []
                # RELEVANCE GATE on the re-add. The held-out single-split R^2 increment alone is an UNCORRECTED linear-usability test: an unregularised regressor overfits
                # idiosyncratic noise on one ~n/3 val split enough to clear the loose 0.005 floor for a feature the relevance screen correctly rejected as within-null (e.g. decoy
                # = x_real**2 on y = sign(x_real): MI ~ 0.00014, below the effective floor, corr -0.04, yet R^2 incr ~0.011). Require the candidate to ALSO clear the SAME
                # marginal-MI relevance floor the screen used (absolute effective floor AND the relative-to-strongest floor) so a below-null raw cannot be resurrected by
                # linear-usability alone - this re-opened exactly the hole the screen floor closes.
                _rp_rel_floor = float(_effective_min_relevance_gain)
                _rp_rel_frac = float(getattr(self, "min_relevance_gain_relative_to_first", 0.0) or 0.0)
                _rp_max_mi = max((float(_v) for _v in cached_MIs.values()), default=0.0) if isinstance(cached_MIs, dict) else 0.0
                _rp_floor = max(_rp_rel_floor, _rp_max_mi * _rp_rel_frac)
                # feature_names_in_ is an ndarray; "or []" would test truthiness and raise on a multi-element array.
                _fni_rp = getattr(self, "feature_names_in_", None)
                _rp_names = list(_fni_rp) if _fni_rp is not None else []
                # Judge candidates strongest-first, ties by name: each accepted copy joins the base before the next one is judged,
                # so the outcome must not depend on where a column sits in the frame.
                _rp_names.sort(key=lambda rn: (-float(cached_MIs.get((_cols_index_r.get(rn, -1),), 0.0)) if isinstance(cached_MIs, dict) else 0.0, str(rn)))
                from scipy.stats import norm as _rp_norm

                _rp_n_cand = sum(
                    1 for _rn in _rp_names if _cols_index_r.get(_rn) is not None and _cols_index_r[_rn] not in _sv_set_r and isinstance(cached_MIs, dict)
                    and float(cached_MIs.get((_cols_index_r[_rn],), 0.0)) > _rp_floor
                )
                _rp_z = float(_rp_norm.isf(0.05 / max(1, _rp_n_cand)))
                for _rn in _rp_names:
                    _ridx = _cols_index_r.get(_rn)
                    if _ridx is None or _ridx in _sv_set_r or _rn not in X.columns:
                        continue
                    _rp_cand_mi = float(cached_MIs.get((_ridx,), 0.0)) if isinstance(cached_MIs, dict) else 0.0
                    if _rp_cand_mi <= _rp_floor:
                        continue  # within-null / below the screen's relevance floor -> not a genuine signal, do not resurrect
                    _rv = _finite_column(X[_rn], _rp_n)  # non-numeric raw (categorical/string) -> not a linear-usability candidate
                    if _rv is None:
                        continue
                    if _rp_r2(_rv) - _rp_r2_base < _RAW_PROTECT_MIN_INCR_R2:
                        continue
                    # The increment is one split's point estimate: require it to exceed its own sampling error (paired per-row squared-error reduction, one-sided,
                    # corrected for the number of candidates judged), so a noise column that happens to clear the effect-size floor on this split is not resurrected.
                    _rp_gain, _rp_se = _rp_r2.paired_gain(_rv)  # type: ignore[attr-defined]
                    if _rp_se > 0.0 and _rp_gain / _rp_se < _rp_z:
                        continue
                    _readd_raw.append(_ridx)
                    _sv_set_r.add(_ridx)
                    _rp_base_cur.append(_rv)
                    _rp_r2 = heldout_r2_scorer(_rp_base_cur, _rp_y, _rp_tr, _rp_va)
                    _rp_r2_base = _rp_r2(None)
                if _readd_raw:
                    selected_vars = list(selected_vars) + _readd_raw
                    if verbose:
                        logger.info(
                            "MRMR raw-feature floor-drop protection: re-added %d held-out-validated raw "
                            "feature(s) the maxT relevance floor dropped (genuine linear usability, not "
                            "high-card noise): %s",
                            len(_readd_raw),
                            [cols[i] for i in _readd_raw],
                        )
    return selected_vars
