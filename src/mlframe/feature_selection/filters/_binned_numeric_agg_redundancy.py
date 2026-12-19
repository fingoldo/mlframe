"""Redundancy-gate builder of the binned numeric aggregation family: bins each candidate (on the device when resident) and keeps those whose CMI about y given their sources clears the permutation-null ceiling (carved from _binned_numeric_agg_fe; re-exported there)."""

from __future__ import annotations

import logging
import math

from mlframe.utils.log_throttle import log_throttle

import numpy as np
from mlframe._finite import all_finite

from ._binned_agg_linear_usability import keeps_from_observed, linear_usability_keeps

logger = logging.getLogger(__name__)


def _candidate_codes(col: np.ndarray, nbins: int, quantile_bin):
    """Equi-frequency codes of one binagg candidate column. Under the strict-resident path an all-finite column is binned on the device and its codes STAY
    there (the CMI scorers below read resident codes in place, so a candidate no longer costs a copy back per column); otherwise the host binner runs."""
    try:
        from mlframe.feature_selection.filters._gpu_strict_fe import fe_gpu_strict_resident_enabled

        if fe_gpu_strict_resident_enabled() and all_finite(col):
            from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin_gpu_resident

            dev = _quantile_bin_gpu_resident(col, nbins)
            if dev is not None:
                return dev
    except Exception as e:
        log_throttle(logger, "binagg_resident_candidate_bin_failed", logging.WARNING, "resident binagg candidate binning failed (%s: %s), using the host binner (slower).", type(e).__name__, e)
    return quantile_bin(col, nbins=nbins)


def _null_tail(null: np.ndarray, z: float) -> float:
    """Upper tail point of a positive, right-skewed null at the one-sided level of the normal z: the quantile of a Gamma fitted to the null by moments, never below the null mean.

    ``null`` is the vector of permutation-null CMI values; ``z`` the family-wise z. With a degenerate null (zero mean or variance) the normal bound ``mean + z * std`` is returned.
    """
    mean, var = float(null.mean()), float(null.var())
    normal_bound = mean + float(z) * math.sqrt(var)
    if not (mean > 0.0 and var > 0.0):
        return normal_bound
    from scipy.stats import gamma, norm

    shape, scale = mean * mean / var, var / mean
    return max(float(gamma.isf(float(norm.sf(float(z))), a=shape, scale=scale)), mean)


def _strata_permuted_labels(y_cls, strata, n_perm: int, seed: int) -> np.ndarray:
    """An (n, n_perm) matrix whose columns are ``y_cls`` permuted WITHIN the strata of ``strata`` (all rows in one stratum when it is None).

    The null of a conditional MI, ``CMI(cand; y | z)``, must keep the dependence of ``y`` on ``z``: shuffling ``y`` over all rows removes it, the
    plug-in estimate under that null sits far lower than the estimate for a candidate that is merely a function of ``z``'s partition (the null
    mean was 0.0008 against 0.0032 within strata on a noise aggregate of an informative group), and every such candidate then looks significant.
    A random permutation followed by a stable sort on the stratum code gives, per stratum, its rows in random order; assigning the labels of those
    rows to the strata's rows in natural order is a uniform permutation within each stratum, in linear time for small integer codes.
    """
    y = np.asarray(y_cls)
    n = y.shape[0]
    if strata is None:
        code = np.zeros(n, dtype=np.uint8)
    else:
        code = np.asarray(strata.get() if hasattr(strata, "get") else strata)
        code = code.astype(np.uint16 if code.size and int(code.max()) < 65535 else np.int64, copy=False)
    rng = np.random.default_rng(int(seed))
    natural = np.argsort(code, kind="stable")
    out = np.empty((n, int(n_perm)), dtype=y.dtype)
    for i in range(int(n_perm)):
        shuffled = rng.permutation(n)
        out[natural, i] = y[shuffled[np.argsort(code[shuffled], kind="stable")]]
    return out


def _labels_for_pair(cache: dict, key: tuple, y_cls, strata, n_perm: int, seed: int) -> np.ndarray:
    """The within-strata permuted labels of one (group, agg) pair, built from the seed of its first candidate and reused by the pair's other statistics (``cache`` holds the last pair only)."""
    if cache.get("key") != key:
        cache["key"] = key
        cache["matrix"] = _strata_permuted_labels(y_cls, strata, n_perm, seed)
    matrix: np.ndarray = cache["matrix"]
    return matrix


def _conditioning_codes(nm: str, srcs, raw: dict, X, src_bins, cache: dict) -> list:
    """The codes ``CMI(candidate; y | z)`` conditions on: the quantile bins of the sources plus the candidate's OWN cells of its group column (the recipe's edges).

    A binned aggregate is a function of its own cells and the fold. Its edges are not the gate's ``nbins_base`` quantile bins, so conditioning on those bins
    alone left the column carrying which side of its own edges the group value falls on: real information about the group column, not about the aggregate.
    On ``y = sign(x1**2 - 1)`` ten of sixteen aggregates of pure-noise columns over ``qbin(x1)`` cleared the null that way (CMI 0.07-0.09 against ceilings near
    0.07); one of them displaced ``x1__He2`` and the held-out AUC of a linear model fell from 0.99 to 0.54."""
    codes = [src_bins(c) for c in srcs]
    own = _own_cells(nm, raw, X, cache)
    if own is not None:
        codes.append(own)
    return codes


def _own_cells(nm: str, raw: dict, X, cache: dict) -> "np.ndarray | None":
    """The cell of the group column each row falls in under the candidate's OWN edges (the recipe's), or ``None`` without edges."""
    r = raw.get(nm) or {}
    gcol, edges = r.get("group_col"), r.get("edges")
    if gcol is None or edges is None or gcol not in X.columns:
        return None
    key = (gcol, len(edges), float(np.sum(edges)) if len(edges) else 0.0)
    own = cache.get(key)
    if own is None:
        from ._binned_numeric_agg_fe import searchsorted_right

        # Intentional float64: the group column is binned against the recipe's float64 edges, as the replay does
        own = np.asarray(searchsorted_right(np.asarray(edges, dtype=np.float64), np.asarray(X[gcol].to_numpy(), dtype=np.float64)), dtype=np.int64)
        cache[key] = own
    return own


def _group_cmis(cands, raw, X, _src_bins, nbins_base, y_cls) -> dict:
    """``CMI(candidate; y | z)`` of every candidate, the statistics of one (group, aggregate) pair sharing their conditioning code, for ALL pairs in one device workload and two reads.

    The plug-in CMI is symmetric in its two variables, so the candidates of a pair stack as the columns of one matrix against the fixed ``y_cls`` and the pair's ``z`` (the layout the permutation null below
    already uses); the entropies and cell counts of every pair stay on the device (``batched_cmi_groups_gpu``), one read gives the code bounds of all the stacked matrices and one the values. Empty when the
    device CMI is off, a code is negative or a group fails: the loop then scores every candidate as before."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _cmi_gpu_enabled, _renumber_joint

    pairs: dict = {}
    for nm in cands.names:
        srcs = tuple(c for c in (raw[nm].get("group_col"), raw[nm].get("agg_col")) if c in X.columns)
        if srcs:
            pairs.setdefault(srcs, []).append(nm)
    y = np.asarray(y_cls).ravel()
    if not pairs or y.size == 0 or int(y.min()) < 0 or not _cmi_gpu_enabled(n=int(y.shape[0]), p=max(len(v) for v in pairs.values()), min_p=1):
        return {}
    try:
        import cupy as cp

        from mlframe.feature_selection.filters._fe_batched_cmi_groups import batched_cmi_groups_gpu

        names_of: list = []
        groups: list = []
        own_cache: dict = {}
        for srcs, names in pairs.items():
            z_joint, z_card = _renumber_joint(*_conditioning_codes(names[0], srcs, raw, X, _src_bins, own_cache))
            if not isinstance(z_card, (int, np.integer)) or int(z_card) <= 0:
                return {}
            cols = [cp.asarray(cands.codes(nm, nbins_base)).ravel() for nm in names]  # resident codes stay on the card; host ones go up once
            groups.append((cp.stack(cols, axis=1), z_joint, int(z_card)))
            names_of.append(names)
        bounds = cp.asnumpy(cp.stack([f(g[0]) for g in groups for f in (cp.min, cp.max)]).astype(cp.int64))  # one read for the code bounds of every stacked matrix
        if int(bounds[0::2].min()) < 0:
            return {}
        kx, ky = int(bounds[1::2].max()) + 1, int(y.max()) + 1
        vals = batched_cmi_groups_gpu(groups, y, kx, ky)
        flat = [nm for names in names_of for nm in names]
        if vals.shape != (len(flat),) or not all_finite(vals):
            return {}
        return {nm: float(v) for nm, v in zip(flat, vals)}
    except Exception as exc:
        log_throttle(logger, "binagg_group_cmi_fallback", logging.WARNING, "grouped binned-aggregate CMI failed (%s: %s); scoring the candidates one by one", type(exc).__name__, exc)
        return {}


def _build_binned_agg_recipes(cands, raw, X, _src_bins, nbins_base, y_cls, min_cmi_gain, _rng, _n_perm, _NULL_Z, kept_cols, reject_sink, linear_usability=True):
    """Build the replayable recipe of every binned-aggregate column; with ``linear_usability`` a column the CMI gate rejects is still kept when it lifts a linear fit."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _cmi_from_binned, _cmi_gpu_enabled, _renumber_joint

    rejected: dict = {}
    labels_cache: dict = {}
    own_cache: dict = {}
    _grouped_cmi = _group_cmis(cands, raw, X, _src_bins, nbins_base, y_cls)
    # One draw from `_rng` for the permutation seed of EVERY (group, agg) pair, in pair order, before any candidate is scored:
    # the seeds do not depend on which candidates pass the CMI floor, on the device path or on a host fallback, so the null of a pair
    # is the same whichever candidate reaches it first.
    pair_keys = list(dict.fromkeys((raw[nm].get("group_col"), raw[nm].get("agg_col")) for nm in cands.names))
    pair_seed_draws = _rng.integers(0, 2**63 - 1, size=len(pair_keys))
    pair_seeds = {key: int(seed) for key, seed in zip(pair_keys, pair_seed_draws)}
    for nm in cands.names:
        srcs = [c for c in (raw[nm].get("group_col"), raw[nm].get("agg_col")) if c in X.columns]
        z_joint = _renumber_joint(*_conditioning_codes(nm, srcs, raw, X, _src_bins, own_cache))[0] if srcs else None
        # bench-attempt-rejected (2026-07-02): routing this binning through batched_quantile_bin_gpu (with a _renumber_joint_gpu joint) FAILED the redundancy suite - its
        # partition differs from _quantile_bin (a genuinely redundant binagg column survived). Unnecessary anyway: _quantile_bin itself already routes large columns to
        # its device twin under the STRICT-resident path (size-gated _quantile_bin_gpu), so this gate's binning is device-backed without a partition change.
        cand_bin = cands.codes(nm, nbins_base)
        cmi = _grouped_cmi[nm] if nm in _grouped_cmi else _cmi_from_binned(cand_bin, y_cls, z_joint)
        null_ceiling = 0.0
        if np.isfinite(cmi) and cmi >= float(min_cmi_gain):
            # BATCHED null (launch-reduction): cand_bin / z_joint are FIXED across the _n_perm shuffles;
            # only the permuted y varies. Plug-in CMI is symmetric in X and Y, so CMI(cand; yp | z) ==
            # CMI(yp; cand | z) - stack the SAME _rng-drawn permuted-y columns into one (n, nperm) matrix
            # and score them all in ONE batched_cmi_gpu workload (cand as the fixed 'y', z as support), replacing _n_perm per-perm _cmi_from_binned calls. Identical
            # permutations -> the null ceiling is selection-equivalent; falls back to the per-perm loop on any error / when GPU is off. The permutation seed is the pair's,
            # drawn above; both paths rebuild the same label matrix from it, so a GPU failure cannot move the verdict (the host fallback still permutes one column at a time).
            _pair_key = (raw[nm].get("group_col"), raw[nm].get("agg_col"))
            _perm_seed = pair_seeds[_pair_key]
            _null = None
            try:
                if _cmi_gpu_enabled(n=int(y_cls.shape[0]), p=int(_n_perm), min_p=2) and int(_n_perm) > 1:
                    from mlframe.feature_selection.filters._fe_batched_mi import batched_cmi_gpu

                    _null = np.asarray(batched_cmi_gpu(_labels_for_pair(labels_cache, _pair_key, y_cls, z_joint, int(_n_perm), _perm_seed), cand_bin, z_joint, codes_trusted=True), dtype=np.float64)  # Intentional float64: permutation-null MI statistic
                    _null = np.where(np.isfinite(_null), _null, 0.0)
            except Exception as e:
                log_throttle(
                    logger,
                    "binagg_gpu_perm_null_fallback",
                    logging.WARNING,
                    "GPU permutation-null batch failed (%s: %s); recomputing the null on the host path. The "
                    "permutations are seeded identically, so the verdict is unchanged -- the GPU cost is not.",
                    type(e).__name__,
                    e,
                )
                _null = None
            if _null is None:
                _null = np.empty(_n_perm, dtype=np.float64)  # Intentional float64: permutation-null MI statistic
                _labels = _labels_for_pair(labels_cache, _pair_key, y_cls, z_joint, int(_n_perm), _perm_seed)
                for _i in range(_n_perm):
                    c0 = _cmi_from_binned(cand_bin, _labels[:, _i], z_joint)
                    _null[_i] = c0 if np.isfinite(c0) else 0.0
            # One-sided upper tail of the null at the family-wise level. The plug-in CMI under the null is positive and skewed to the right (close to a
            # scaled chi-square), so a normal bound ``mean + z * std`` sits below its true tail: a Gamma fitted to the null's mean and variance is used,
            # and the normal bound stays as the floor when the null is degenerate.
            null_ceiling = _null_tail(_null, _NULL_Z)
        if np.isfinite(cmi) and cmi >= float(min_cmi_gain) and cmi > null_ceiling:
            kept_cols.append(nm)
        else:
            rejected[nm] = (srcs, cmi, null_ceiling)
    if linear_usability and rejected:
        _keep_linearly_usable(cands, raw, X, _src_bins, nbins_base, y_cls, rejected, kept_cols)
        order = {name: i for i, name in enumerate(cands.names)}
        kept_cols.sort(key=order.__getitem__)
    if reject_sink is None:
        return
    kept_set = set(kept_cols)
    for nm, (srcs, cmi, null_ceiling) in rejected.items():
        if nm in kept_set:
            continue
        try:
            reject_sink(
                gate="binagg_source_redundancy", candidate=str(nm),
                operands=tuple(srcs), operator="binned_numeric_agg_redundancy_gate",
                observed=float(cmi) if np.isfinite(cmi) else 0.0,
                threshold=max(float(min_cmi_gain), float(null_ceiling)),
                reason="binagg CMI about y given its sources does not clear the permutation-null ceiling",
            )
        except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
            logger.debug("suppressed: %s", e)
            pass


def _pair_usability_tasks(cands, rejected, by_pair, nbins_base, src_bins, raw=None, X=None):
    """Yield ``(names, source columns, host codes, cell ids, pair key)`` of each (group, agg) pair, building the pair's device codes when it is asked for.

    The cell ids are the candidates' own cells of the group column (the recipe's edges) when known: the replayed column is constant on those, so its gain and
    the null of permuted cells are taken over them, not over the gate's finer quantile bins of the group."""
    own_cache: dict = {}
    for (group_col, agg_col), names in by_pair.items():
        # the codes stay where ``cands`` built them (the test reads only its subsampled rows, so a device array is indexed there); copying every full column to the host
        # here held 80 MB per column of every pair in flight at 10 million rows
        codes = {nm: cands.codes(nm, nbins_base) for nm in names}
        own = _own_cells(names[0], raw, X, own_cache) if raw is not None and X is not None else None
        yield names, rejected[names[0]][0], codes, own if own is not None else src_bins(group_col), f"{group_col}|{agg_col}"


def _keep_linearly_usable(cands, raw, X, _src_bins, nbins_base, y_cls, rejected, kept_cols) -> None:
    """Add to ``kept_cols`` the columns the CMI gate rejected that lift an out-of-fold linear fit over their raw sources.

    A binned-aggregate column is a function of its group's cell, which is the partition the CMI test conditions on, so it reads as redundant to
    any model that can use the raw group. A linear model cannot. The columns of one (group, agg) pair are tested together and the family-wise
    level 0.05 is split over the pairs (see ``_binned_agg_linear_usability``).
    """
    by_pair: dict = {}
    for nm in rejected:
        group_col, agg_col = raw[nm].get("group_col"), raw[nm].get("agg_col")
        if rejected[nm][0] and group_col in X.columns:
            by_pair.setdefault((group_col, agg_col), []).append(nm)
    level = 0.05 / max(1, len({(raw[n].get("group_col"), raw[n].get("agg_col")) for n in cands.names}))
    # The codes come from the device (one pass per pair, here and in order); the test of each pair is host arithmetic on its own seeded draws, so the pairs run on the edge-jobs pool and are folded in pair order.
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs
    from ._fe_deadline import _state as _deadline_state, fe_deadline_scope

    deadline = getattr(_deadline_state, "deadline", None)

    def _run(item):
        """The usability test of one pair, with the fit's wall-clock budget published to the worker thread: from its batched device state when there is one,
        else the host form."""
        task, dev = item
        names, srcs, codes, cell_ids, pair_key = task
        with fe_deadline_scope(deadline):
            if dev is not None:
                return sorted(keeps_from_observed(dev, level, pair_key), key=names.index)
            return sorted(linear_usability_keeps(X, srcs, codes, y_cls, cell_ids, level, pair_key), key=names.index)

    from ._binned_agg_linear_usability_batch_gpu import observed_gains_batches

    # lazy: the device codes of a chunk of pairs are built and their states computed in one device pass while the pool tests the previous chunk's pairs
    tasks = observed_gains_batches(X, _pair_usability_tasks(cands, rejected, by_pair, nbins_base, _src_bins, raw, X), y_cls)
    jobs = _resolve_edge_jobs(None, len(by_pair))
    if jobs > 1 and len(by_pair) > 3:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            # at most ``jobs + 1`` pairs in flight: submitting every task at once drained the lazy generator, so every pair's host codes existed together (gigabytes at
            # 10 million rows); the results keep the pairs' order
            from collections import deque

            results = []
            pending: "deque" = deque()
            for t in tasks:
                pending.append(pool.submit(_run, t))
                if len(pending) > jobs:
                    results.append(pending.popleft().result())
            while pending:
                results.append(pending.popleft().result())
    else:
        results = [_run(t) for t in tasks]
    for kept in results:
        kept_cols.extend(kept)
