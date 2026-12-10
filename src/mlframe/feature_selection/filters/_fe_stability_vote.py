"""Cross-fold recipe stability voting.

A near-free CONSENSUS layer over the existing FE gates. The expensive MRMR FE
search runs ONCE on the full data (unchanged); this module adds a cheap K-fold
*confirmation*: every surviving ``unary_binary`` recipe is REPLAYED (leak-safe -
the recipe is fixed, only the rows change) on K held-out folds, its uplift gate
statistic recomputed on each fold, and the recipe admitted into the support only
if it clears the gate in ``>= ceil(quorum * K)`` folds.

Why this is orthogonal to what already ships
--------------------------------------------
* ``_stability_fe.py`` (Layer 36) does bootstrap voting but as a separate opt-in
  estimator that REFITS MRMR N times - expensive, not default-wired. THIS reuses
  the single full-fit's recipes and only REPLAYS them on folds -> no refit, so the
  added cost is K cheap quantile-bin + plug-in-MI passes per recipe.
* The order-2 / order-3 maxT permutation floors kill the chance-MAX candidate
  WITHIN a fold (best-of-pool selection bias). This kills a different failure: a
  recipe that won only on a fold-specific QUIRK of the full-data split - its
  uplift is carried by a handful of rows that happen to sit in the training
  split, and collapses on the held-out folds. maxT cannot see that; cross-fold
  voting can.

Leak-safety
-----------
``apply_recipe`` replays a recipe from its frozen ``extra`` (quantile edges,
prewarp coeffs, gate medians - all pinned at full-fit time) WITHOUT any y
reference, so replaying on a held-out fold is leakage-free by construction. The
per-fold gate statistic compares ``MI(engineered_fold; y_fold)`` against the
fold's source-operand marginal MIs - a held-out re-evaluation of the same
uplift the in-fit gate used.

Scope
-----
Only ``unary_binary`` recipes (the numeric pair-FE survivors built in
``_mrmr_fe_step``) are voted on - they are the fold-specific-quirk-prone family
the backlog targets. Other recipe kinds (cat-FE encoders, orth-basis, cluster
aggregates, hinge / wavelet) are passed through untouched: they either carry no
per-fold gate analogue here or are produced by separate stages with their own
held-out validation. The voter is a no-op when fewer than 2 such recipes exist.


Backends and memory (2026-11-16): the vote owns no array kernel. Each fold is a row block of ``n / K`` rows replayed for one recipe at a time (the fold frames are cached per fold), so the working set is a
fold of the operands and codes, not the recipe pool; the statistics are ``_cmi_from_binned`` of ``_mi_greedy_cmi_fe`` and, under STRICT-resident, the replay and binning run on the device
(``_replay_codes_on_device``). ``audits/2026-10-22/profiles/_fe_stability_vote.md`` has the measured figures."""
from __future__ import annotations

import logging
import math
import os
from typing import Any, Optional

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.utils.frame_rows import take_rows
from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._ktc_fallback import ktc_device_chooser
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

DEVICE_FALLBACK_ROWS = 80_000  # work = fold rows x recipes at which the batched device replay beats the per-job host replay (measured crossover: 4 recipes x 20000 rows, host 0.165 s, device 0.163 s; 28 recipes 0.95 s vs 0.68 s)
_SPEC = None  # the kernel_tuner entry of the vote's device replay; None until a sweep is registered, the floor above decides
_vote_device_chosen = ktc_device_chooser(__name__, "fe_stability_vote", env="MLFRAME_FE_VOTE_DEVICE", pairs=True)


def _device_replay_enabled(fold_rows: int, n_recipes: int) -> bool:
    """Whether the batched device replay of the vote runs: always under STRICT-resident, else when a GPU is usable, ``MLFRAME_FE_VOTE_DEVICE`` (``0`` / ``1``) does not force a side and the
    work (fold rows x recipes) reaches the floor / the tuned crossover. The per-recipe, per-fold host replay (pandas slice, numpy ufuncs, host binner) is the fallback of every job the device skips."""
    from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

    if fe_gpu_strict_resident_enabled():
        return True
    from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled

    if gpu_globally_disabled() or not cuda_available_for_run():
        return False
    forced = os.environ.get("MLFRAME_FE_VOTE_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    return bool(_vote_device_chosen(int(fold_rows), int(n_recipes)))


def resolve_adaptive_vote_k(k_param: Any, n_rows: int, *, min_rows_per_fold: int = 100) -> int:
    """Resolve ``fe_stability_vote_k`` into the K actually used for the cross-fold recipe vote.

    Audit follow-up (hardcoded-threshold bench, 2026-06-13): a fixed K is independent of n, but the
    bench showed LOWERING K degrades the vote (k=3 on the F2 archetype at n=2500 lost the good
    feature: MAE 1.985 vs 0.917 at k=5), so a naive "small K on small n" would HURT. This resolver is
    the GUARDED hybrid: an explicit int is honoured VERBATIM (default 5 -> byte-identical to the
    pre-2026-06-13 behaviour), and only the opt-in sentinel ``"auto"`` adapts - and it adapts ONLY
    DOWNWARD for genuinely tiny n where 5 folds cannot keep ``min_rows_per_fold`` rows each, never
    above 5. So ``"auto"`` == 5 for n >= 5*min_rows_per_fold (=500 by default) and degrades to 2-4
    only when the data cannot sustain 5 reliable folds.
    """
    if isinstance(k_param, str) and k_param.strip().lower() == "auto":
        # guard a degenerate min_rows_per_fold (public param) against div-by-zero.
        _rpf = max(1, int(min_rows_per_fold))
        return int(min(5, max(2, int(n_rows) // _rpf)))
    return int(k_param)


def _quorum_folds(quorum: float, n_folds: int) -> int:
    """Folds a recipe must clear: ``ceil(quorum * n_folds)`` with the product's float representation error (0.7 * 10 is 7.000000000000001) removed."""
    return math.ceil(float(quorum) * int(n_folds) - 1e-9)


def _fold_indices(n: int, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """K disjoint held-out fold index arrays (shuffled, near-equal sizes).

    A shuffled KFold partition: every row is the held-out test row of exactly
    one fold. ``rng`` makes the partition reproducible from the MRMR seed.
    """
    perm = rng.permutation(n)
    return [np.sort(part) for part in np.array_split(perm, k)]


def _vote_folds(cv_policy: Any, n: int, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Held-out fold index arrays: forward-chained time blocks under a temporal shared policy (no fold tests on rows that have a later row in its
    training part, audit 24-F45), whole groups under a grouped policy, else the seeded shuffled partition. A temporal vote has ``k - 1`` folds:
    the first block has no earlier data and is never a test set, and the quorum adapts to the folds actually evaluated."""
    from mlframe.feature_selection.cv_policy import forward_chain_folds, partition_folds

    policy_folds = forward_chain_folds(cv_policy, n, k)
    if policy_folds is None:
        policy_folds = partition_folds(cv_policy, n, k)
    return [te for _, te in policy_folds] if policy_folds is not None else _fold_indices(n, k, rng)


def _marginal_mi(x_codes: np.ndarray, y_codes: np.ndarray) -> float:
    """Miller-Madow-debiased plug-in ``MI(X; Y)`` from integer bin codes.

    Reuses the exact CMI primitive the in-fit S5 engineered-redundancy gate
    scores with (``z_joint=None`` reduces it to marginal MI), so the held-out
    statistic is on the SAME debiased scale as the production estimator - no
    second MI kernel, no scale skew.
    """
    from ._mi_greedy_cmi_fe import _cmi_from_binned

    return float(_cmi_from_binned(x_codes, y_codes, None))


def _recipe_clears_fold(
    *,
    eng_codes: np.ndarray,
    src_a_codes: Optional[np.ndarray],
    src_b_codes: Optional[np.ndarray],
    y_codes: np.ndarray,
    prevalence: float,
    alt_acceptance: bool = False,
) -> bool:
    """Whether ``eng_codes`` clears the held-out uplift gate on one fold.

    Mirrors the in-fit gate (``_mrmr_fe_step``): the engineered column's joint
    information with y must beat the sum of its source operands' marginal MIs by
    the prevalence ratio. When both operands' marginal MIs are ~0 (the canonical
    zero-marginal / XOR pair), any positive engineered MI clears - exactly the
    in-fit ``ind_elems_mi_sum <= 0`` branch. Source codes may be ``None`` (the
    operand was an engineered parent whose raw column is not directly available);
    a missing operand contributes 0 to the marginal sum, matching the in-fit
    treatment of a zero-MI operand.

    ``alt_acceptance``: the recipe was admitted in-fit via the
    ALTERNATIVE acceptance path - the per-operand learned PRE-WARP uplift gate or
    the gate_med path - NOT the elementary ``eng_mi > sum_marg`` joint-prevalence
    gate. A prewarp recipe is a 1-D summary of a 2-D NON-monotone product whose
    whole reason for its dedicated acceptance path is that it CANNOT beat the raw
    operand marginal sum (the elementary library is representationally blind to the
    non-monotone inner); applying the ``eng_mi > sum_marg`` bar here would
    STRUCTURALLY drop every genuine prewarp recovery. For these recipes the
    held-out confirmation is the SAME signal test the prewarp gate uses - the
    engineered column must carry genuine information about y - so any positive
    held-out MI clears (the marginal-sum comparison does not apply). Empirically
    this only becomes load-bearing once a SECOND unary_binary recipe exists (the
    voter is a <2-recipe no-op otherwise); the auto-escalation residual complement
    introduced that second recipe and wrongly dropped the genuine prewarp capture.
    """
    eng_mi = _marginal_mi(eng_codes, y_codes)
    if eng_mi <= 0.0:
        return False
    if alt_acceptance:
        # Prewarp / gate_med alternative-acceptance recipe: genuine positive
        # held-out MI is the confirmation (the elementary marginal-sum bar does
        # not apply - see docstring).
        return True
    sum_marg = 0.0
    if src_a_codes is not None:
        sum_marg += _marginal_mi(src_a_codes, y_codes)
    if src_b_codes is not None:
        sum_marg += _marginal_mi(src_b_codes, y_codes)
    if sum_marg <= 0.0:
        # Zero-marginal / hidden-pair (XOR): any positive engineered MI is signal.
        return True
    return eng_mi > sum_marg * prevalence


_slice_fold = take_rows


def _raw_values(X: Any, name: str, raw_set: set, n: int, _raw_col_cache: dict) -> Optional[np.ndarray]:
    """The full-length criterion-dtype values of raw source column ``name``, extracted once per vote into ``_raw_col_cache``; ``None`` for an engineered parent, a failed extraction or a length mismatch."""
    from mlframe.feature_selection.filters.engineered_recipes.shared import extract_column as _extract_column

    if name not in raw_set:
        return None  # engineered parent: scored with a None leg
    vals = _raw_col_cache.get(name)
    if vals is None:
        try:
            vals = np.asarray(_extract_column(X, name), dtype=_crit_np_dtype()).ravel()
        except Exception as e:
            logger.warning("_raw_codes: could not extract raw source column %r, scoring it as a None leg: %s", name, e)
            return None
        _raw_col_cache[name] = vals
    if vals.shape[0] != n:
        return None
    return vals


def _raw_fold_codes(X: Any, name: str, idx: np.ndarray, raw_set: set, n: int, nbins: int, _raw_col_cache: dict) -> Optional[np.ndarray]:
    """Return quantile-binned codes for raw source column ``name`` restricted to fold rows ``idx``, caching the full-frame float extraction across folds; ``None`` for engineered parents or extraction failure."""
    from ._mi_greedy_cmi_fe import _quantile_bin

    vals = _raw_values(X, name, raw_set, n, _raw_col_cache)
    if vals is None:
        return None
    return _quantile_bin(vals[idx], nbins=nbins)


def _operand_codes(X: Any, name: Optional[str], idx: np.ndarray, fold_no: int, raw_set: set, n: int, nbins: int, cache: dict, pre_codes: Optional[dict]) -> Optional[np.ndarray]:
    """Fold codes of source operand ``name`` (``None`` for no operand): the batched device codes when ``_batched_replay_codes`` produced them, else the per-column binner."""
    if name is None:
        return None
    hit = (pre_codes or {}).get((("raw", name), fold_no))
    if hit is not None:
        return np.asarray(hit)
    return _raw_fold_codes(X, name, idx, raw_set, n, nbins, cache)


@oom_resilient
def _replay_codes_on_device(recipe: Any, X_fold: Any, nbins: int) -> Optional[np.ndarray]:
    """Host int64 equi-frequency codes of the replayed ``unary_binary`` recipe on one fold, the column replayed and binned on the device; ``None`` when the device route does not apply
    (strict-resident mode off, a recipe the device replay does not cover, or any device failure), and the caller replays on the host as before.

    The values never visit the host: the replayed column stays resident, is cast the way the host binner casts it (criterion dtype, then the binner's float type) and binned by the
    sync-free device binner; only the codes come back, as int16, instead of the float column and then the codes."""
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        if not fe_gpu_strict_resident_enabled() or int(nbins) > 32767:
            return None
        import cupy as cp

        from ._mi_greedy_cmi_fe_binning import _qbin_float_dtype, _sync_free_qbin_codes
        from .engineered_recipes import apply_unary_binary_gpu_resident

        column = apply_unary_binary_gpu_resident(recipe, X_fold)
        if column is None:
            return None
        column = column.astype(_crit_np_dtype(), copy=False).astype(_qbin_float_dtype(), copy=False)
        codes = _sync_free_qbin_codes(cp, column, int(nbins))
        return np.asarray(cp.asnumpy(codes.astype(cp.int16))).astype(np.int64)
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "_fe_stability_vote.except_206", logging.WARNING, "Stability vote: the device replay of a recipe failed (%s: %s); replaying on the host.", type(exc).__name__, exc)
        return None


def _recipe_source_columns(recipes: Any) -> Optional[list]:
    """The sorted source column names that replaying ``recipes`` reads (their ``src_names`` and those of every recipe nested in ``extra``), or ``None`` when a recipe exposes none (the whole frame is then sliced)."""
    seen: set = set()

    def walk(r: Any, depth: int = 0) -> bool:
        """Collect the sources of ``r`` and its nested recipes; False when ``r`` names none."""
        names = tuple(getattr(r, "src_names", ()) or ())
        if not names or depth > 8:
            return False
        seen.update(names)
        for val in (getattr(r, "extra", None) or {}).values():
            if hasattr(val, "src_names") and not walk(val, depth + 1):
                return False
        return True

    for r in recipes:
        if not walk(r):
            return None
    return sorted(seen)


def _column_subset(X: Any, cols: list) -> Any:
    """``X`` restricted to ``cols`` (pandas or polars); the frame itself when it is neither or a column is missing."""
    try:
        if hasattr(X, "columns") and hasattr(X, "iloc") and all(c in X.columns for c in cols):
            return X[cols]
        if hasattr(X, "select") and hasattr(X, "columns") and all(c in X.columns for c in cols):
            return X.select(cols)
    except Exception as exc:
        logger.debug("Stability vote: column subset of the fold frame failed (%s: %s); slicing the whole frame.", type(exc).__name__, exc)
    return X


def _fold_frame(cache: dict, fold_no: int, idx: np.ndarray, X: Any) -> Any:
    """The rows ``idx`` of ``X``, sliced once per fold for every recipe of the vote: the recipes replay on read-only slices of the same folds, and a slice of all the columns of a 100000-row frame costs 14 ms
    (155 slices, 2.1 s, in a default fit with 31 recipes over 5 folds). ``cache`` is the vote's own per-call dict (its keys are column names, so a tuple key cannot collide); the slice is replaced
    when the fold's index array is another object."""
    key = ("__fold_frame__", fold_no)
    hit = cache.get(key)
    if hit is None or hit[0] is not idx:
        cols = cache.get("__fold_cols__")
        hit = (idx, _slice_fold(_column_subset(X, cols) if cols else X, idx))
        cache[key] = hit
    return hit[1]


_REPLAY_THREADS = 8  # upper bound of the pool that replays the host-only recipes of one fold (the numpy ufuncs release the interpreter lock)


def _host_replay(recipe: Any, X_fold: Any, n_rows: int) -> Optional[np.ndarray]:
    """The replay of a recipe the device cannot rebuild itself (a nested basis parent, a ``prewarp`` unary) done on the host exactly as the per-job path does, as one criterion-dtype column;
    ``None`` when the replay fails or has the wrong length (the per-job path then handles the recipe and logs it as before)."""
    from .engineered_recipes import apply_recipe

    try:
        eng_fold = np.asarray(apply_recipe(recipe, X_fold)).ravel()
    except Exception as exc:
        log_throttle(logger, "_fe_stability_vote.host_replay", logging.WARNING, "Stability vote: recipe failed to replay on a fold (%s: %s); left to the per-job path.", type(exc).__name__, exc)
        return None
    if eng_fold.shape[0] != n_rows:
        return None
    return np.asarray(eng_fold, dtype=_crit_np_dtype())


def _host_replays(recipes: list, X_fold: Any, n_rows: int) -> "list[Optional[np.ndarray]]":
    """:func:`_host_replay` of every recipe of ``recipes`` in order, on a thread pool when there are several."""
    if len(recipes) < 2:
        return [_host_replay(r, X_fold, n_rows) for r in recipes]
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    # the pool takes this cascade's share of the cores (the same rule as every edge pool): three cascades running together each opened a pool of eight on eight logical cores
    workers = max(1, min(_REPLAY_THREADS, _resolve_edge_jobs(None, len(recipes))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda r: _host_replay(r, X_fold, n_rows), recipes))


_BATCH_ELEMENTS = 32 * 1024 * 1024  # replayed values held on the device per binning block (recipes x fold rows)


def _flush_fold_codes(cp: Any, nbins: int, cols: list, names: list, out: dict, fold_no: int) -> None:
    """Bin the collected device columns of one fold together (``qbin_codes_rows``), store their host codes under ``(name, fold_no)`` and empty the buffers."""
    from ._qbin_rows_gpu import qbin_codes_rows

    if not cols:
        return
    codes = cp.asnumpy(qbin_codes_rows(cp, cp.stack(cols, axis=0), int(nbins)).astype(cp.int16)).astype(np.int64)
    for row, name in enumerate(names):
        out[(name, fold_no)] = codes[row]
    names.clear()
    cols.clear()


def _batched_replay_codes(voted: dict, folds: list, X: Any, nbins: int, cache: dict, raw_set: set, n: int) -> dict:
    """``{(recipe name, fold no): host int64 codes}`` of every device-replayable recipe, and ``{(("raw", source name), fold no): codes}`` of every raw source operand (the host binner's float input binned on the device), the recipes of a fold replayed on the device and binned TOGETHER (one row-batched binning per block of recipes,
    ``qbin_codes_rows``) instead of one column-at-a-time binner call per (recipe, fold) job. Empty when the strict-resident mode is off or a device step fails (the per-job paths then run as before)."""
    try:
        if not folds or int(nbins) > 32767 or not _device_replay_enabled(int(folds[0].shape[0]), len(voted)):
            return {}
        import cupy as cp

        from ._mi_greedy_cmi_fe_binning import _qbin_float_dtype
        from .engineered_recipes.shared import apply_unary_binary_gpu_resident_batch

        out: dict = {}
        for fold_no, idx in enumerate(folds):
            X_fold = _fold_frame(cache, fold_no, idx, X)
            names: list = []
            cols: list = []
            per_block = max(1, _BATCH_ELEMENTS // max(1, int(idx.shape[0])))

            n_fold = int(idx.shape[0])
            # the recipes of a fold are replayed in blocks: one batched device replay per block (the operand matrix holds the block's
            # operands only), so the working set stays within _BATCH_ELEMENTS whatever the recipe count
            replayed: dict = {}
            items = list(voted.items())
            step = max(1, _BATCH_ELEMENTS // max(1, n_fold))
            for s0 in range(0, len(items), step):
                replayed.update(apply_unary_binary_gpu_resident_batch(dict(items[s0 : s0 + step]), X_fold))
            host_names = [name for name, column in replayed.items() if column is None]
            for name, values in zip(host_names, _host_replays([voted[nm] for nm in host_names], X_fold, n_fold)):
                replayed[name] = None if values is None else cp.asarray(values)
            for name, column in replayed.items():
                if column is None or int(column.shape[0]) != n_fold:
                    continue
                cols.append(column.astype(_crit_np_dtype(), copy=False).astype(_qbin_float_dtype(), copy=False))
                names.append(name)
                if len(cols) >= per_block:
                    _flush_fold_codes(cp, nbins, cols, names, out, fold_no)
            _flush_fold_codes(cp, nbins, cols, names, out, fold_no)
            raw_names = sorted({nm for r in voted.values() for nm in (tuple(getattr(r, "src_names", ()) or ())[:2]) if nm in raw_set})
            for name in raw_names:
                vals = _raw_values(X, name, raw_set, n, cache)
                if vals is None:
                    continue
                cols.append(cp.asarray(vals[idx]).astype(_qbin_float_dtype(), copy=False))
                names.append(("raw", name))
                if len(cols) >= per_block:
                    _flush_fold_codes(cp, nbins, cols, names, out, fold_no)
            _flush_fold_codes(cp, nbins, cols, names, out, fold_no)
        return out
    except Exception as exc:
        log_throttle(logger, "_fe_stability_vote.batched_replay", logging.WARNING, "Stability vote: the batched device replay failed (%s: %s); replaying per recipe.", type(exc).__name__, exc)
        return {}


def _vote_recipe_over_folds(
    eng_name: str, recipe: Any, folds: list, X: Any, y_codes: np.ndarray, src_a: Optional[str], src_b: Optional[str], _alt_acceptance: bool,
    raw_set: set, n: int, nbins: int, _raw_col_cache: dict, pre_codes: Optional[dict] = None,
) -> tuple:
    """Replay one recipe on every held-out fold and count the folds whose uplift gate it clears; returns ``(passes, evaluated)``."""
    from ._mi_greedy_cmi_fe import _quantile_bin
    from .engineered_recipes import apply_recipe

    passes = 0
    evaluated = 0
    for fold_no, idx in enumerate(folds):
        X_fold = _fold_frame(_raw_col_cache, fold_no, idx, X)
        eng_codes = (pre_codes or {}).get((eng_name, fold_no))
        if eng_codes is None:
            eng_codes = _replay_codes_on_device(recipe, X_fold, nbins)
        if eng_codes is not None:
            if eng_codes.shape[0] != idx.shape[0]:
                continue
        else:
            try:
                eng_fold = np.asarray(apply_recipe(recipe, X_fold)).ravel()
            except Exception as exc:
                # A recipe that cannot replay on a fold is not penalised here -
                # transform()-time replay safety is a separate concern. Skip the
                # fold; if every fold fails to replay the recipe is left admitted.
                log_throttle(
                    logger, "_fe_stability_vote.fold_replay", logging.WARNING,
                    "Stability vote: recipe '%s' failed to replay on a fold (%s: %s); skipping fold.",
                    eng_name, type(exc).__name__, exc,
                )
                continue
            if eng_fold.shape[0] != idx.shape[0]:
                continue
            eng_codes = _quantile_bin(np.asarray(eng_fold, dtype=_crit_np_dtype()), nbins=nbins)
        a_codes = _operand_codes(X, src_a, idx, fold_no, raw_set, n, nbins, _raw_col_cache, pre_codes)
        b_codes = _operand_codes(X, src_b, idx, fold_no, raw_set, n, nbins, _raw_col_cache, pre_codes)
        y_fold = y_codes[idx]
        evaluated += 1
        if _recipe_clears_fold(
            eng_codes=eng_codes,
            src_a_codes=a_codes,
            src_b_codes=b_codes,
            y_codes=y_fold,
            prevalence=1.0,
            alt_acceptance=_alt_acceptance,
        ):
            passes += 1
    return passes, evaluated


def confirm_recipes_cross_fold(
    *,
    recipes: dict,
    X: Any,
    y_codes: np.ndarray,
    feature_names_in: list,
    nbins: int,
    k: int = 5,
    quorum: float = 0.6,
    rng: Optional[np.random.Generator] = None,
    verbose: int = 0,
    # REJECTION-LEDGER out-param (additive): when a dict is passed, the voter
    # records ``{eng_name -> {"passes", "evaluated", "need_eff", "src_names"}}`` for every
    # FAILED recipe so the caller can append a per-gate rejection record with the real margin
    # (passes vs the quorum bar) WITHOUT recomputing the vote. Pure-record; never changes which
    # recipes fail. ``None`` (default) = legacy behaviour, no diagnostics captured.
    diagnostics_out: Optional[dict] = None, cv_policy: Any = None,
) -> set:
    """Vote each ``unary_binary`` recipe across K held-out folds; return the
    set of engineered names that FAILED the quorum (caller drops them).

    Parameters
    ----------
    recipes
        ``{engineered_name -> EngineeredRecipe}`` (the live ``engineered_recipes``
        dict built during the FE step). Only ``unary_binary`` recipes are voted.
    X
        The (possibly augmented) fit-time frame. Must still carry every RAW
        ``feature_names_in`` column - ``apply_recipe`` extracts source columns by
        name. A DataFrame (pandas / polars) or ndarray (column-name lookup then
        falls back through ``_extract_column``).
    y_codes
        Discretised target codes (``classes_y`` - the SAME codes the MI sweep
        scored against), length == n_rows.
    feature_names_in
        Raw input feature names; a recipe whose ``src_names`` are all raw is
        directly fold-replayable. Nested-engineered operands replay recursively
        via ``apply_recipe`` and are scored with a ``None`` source-MI leg.
    nbins
        Quantile-bin count for re-binning the held-out source operands + the
        engineered column (matches ``quantization_nbins``).
    k
        Number of folds (>= 2). Below 2 the voter is a structural no-op.
    quorum
        Fraction of folds a recipe must clear. The pass bar is
        ``ceil(quorum * k)`` folds. ``quorum <= 0`` admits everything (no-op);
        values are clamped to (0, 1].
    rng
        Reproducible fold partition; defaults to a fresh default_rng.

    Returns
    -------
    Set of engineered names that did NOT clear the quorum (to be dropped). Empty
    when voting is a no-op (k < 2, quorum <= 0, fewer than 2 unary_binary
    recipes, or n too small to fold).
    """

    failed: set = set()
    if not recipes or k is None or int(k) < 2:
        return failed
    q = float(quorum)
    if q <= 0.0:
        return failed
    if q > 1.0:
        q = 1.0
    k = int(k)

    # Only the numeric pair-FE family is fold-prone enough to vote (see module docstring).
    voted = {nm: r for nm, r in recipes.items() if getattr(r, "kind", None) == "unary_binary"}
    if len(voted) < 2:
        return failed

    n = int(getattr(X, "shape", (0,))[0]) if hasattr(X, "shape") else 0
    y_codes = np.asarray(y_codes).ravel()
    if n <= 0 or y_codes.shape[0] != n:
        return failed
    # Need at least 2 rows per fold for a meaningful MI estimate.
    if n < 2 * k:
        return failed

    from ._mi_greedy_cmi_fe import _quantile_bin

    # TARGET ANCHOR RE-BINNING (IRON RULE / drop_redundant_raw_operands precedent,
    # _mrmr_fit_impl.py:6603). The ``classes_y`` codes the FE sweep scored against
    # are the SCREENING-level target binning - on a skewed regression target that
    # is value-edge, HIGH-cardinality and HEAVILY imbalanced (e.g. 26 unequal
    # levels for ``y=a**2/b + log(c)*sin(d)``). Scoring the held-out uplift gate
    # with that anchor while the engineered column + source operands are re-binned
    # equi-frequency to ``nbins`` mismatches the two MI scales: the high-cardinality
    # target inflates the finite-sample joint-MI bias ASYMMETRICALLY (more for the
    # 2-D engineered leg than the 1-D source legs), which collapsed the uplift ratio
    # and DROPPED the genuine div(sqr(a),abs(b)) / mul(log(c),sin(d)) recipes (passes
    # 1/5). Re-bin the target equi-frequency to ``nbins`` so y, the engineered column
    # and the source operands share ONE balanced binning -> the ratio is faithful and
    # the genuine recipes clear the quorum. Monotone re-binning of integer codes
    # preserves the target's information ordering.
    y_codes = _quantile_bin(np.asarray(y_codes, dtype=_crit_np_dtype()), nbins=nbins)

    if rng is None:
        rng = np.random.default_rng(0)  # fixed default seed: the stability-vote folds must not change run to run
    folds = _vote_folds(cv_policy, n, k, rng)
    need = _quorum_folds(q, k)

    raw_set = set(feature_names_in or [])

    _raw_col_cache: dict = {}
    _fold_cols = _recipe_source_columns(voted.values())
    if _fold_cols:
        _raw_col_cache["__fold_cols__"] = _fold_cols  # fold slices carry only the columns the voted recipes read
    pre_codes = _batched_replay_codes(voted, folds, X, nbins, _raw_col_cache, raw_set, n)

    for eng_name, recipe in voted.items():
        src = tuple(getattr(recipe, "src_names", ()) or ())
        src_a = src[0] if len(src) >= 1 else None
        src_b = src[1] if len(src) >= 2 else None
        # ALTERNATIVE-ACCEPTANCE recipe detection: a recipe whose
        # operand used the learned ``prewarp`` (or ``gate_med``) pseudo-unary was
        # admitted in-fit via the prewarp-uplift / gate alternative path, NOT the
        # elementary ``eng_mi > sum_marg`` gate - so it must not be voted against
        # that bar (see ``_recipe_clears_fold``). The fit-time spec is persisted
        # flat in ``recipe.extra`` as ``prewarp_<side>_coef`` / ``gate_med_<side>_median``.
        _rx = getattr(recipe, "extra", None) or {}
        _alt_acceptance = any(
            _k in _rx for _k in (
                "prewarp_a_coef", "prewarp_b_coef",
                "gate_med_a_median", "gate_med_b_median",
            )
        )
        passes, evaluated = _vote_recipe_over_folds(
            eng_name, recipe, folds, X, y_codes, src_a, src_b, _alt_acceptance, raw_set, n, nbins, _raw_col_cache, pre_codes,
        )
        # No fold could be evaluated (replay failed everywhere) -> leave admitted.
        if evaluated == 0:
            continue
        # Scale the quorum to the number of folds actually evaluated so a recipe
        # that could not replay on a fold is not unfairly penalised.
        need_eff = need if evaluated == k else _quorum_folds(q, evaluated)
        _reject_recipe_below_quorum(passes, need_eff, failed, eng_name, diagnostics_out, evaluated, src, verbose)

    if failed and verbose:
        logger.info(
            "Cross-fold stability vote: dropped %d/%d unary_binary recipe(s) as fold-specific "
            "(K=%d, quorum=%.2f).",
            len(failed), len(voted), k, q,
        )
    return failed


def _reject_recipe_below_quorum(passes, need_eff, failed, eng_name, diagnostics_out, evaluated, src, verbose):
    """Reject a recipe that passed fewer folds than the quorum asks for: add it to failed and record the pass counts for the diagnostics."""
    if passes < need_eff:
        failed.add(eng_name)
        if diagnostics_out is not None:
            diagnostics_out[eng_name] = {
                "passes": int(passes),
                "evaluated": int(evaluated),
                "need_eff": int(need_eff),
                "src_names": src,
            }
        if verbose:
            logger.info(
                "Stability vote: DROPPED engineered '%s' -- cleared the held-out uplift "
                "gate in only %d/%d folds (quorum %d).",
                eng_name, passes, evaluated, need_eff,
            )
