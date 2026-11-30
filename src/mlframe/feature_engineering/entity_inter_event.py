"""Inter-event (time-gap) and group-aggregate features from an entity grouping key.

Composes ``feature_engineering.grouped`` primitives — ``per_group_shift`` (lag/lead within a group) and
``iter_group_segments`` (sort-once group segmentation) — into the "inter-event" feature family that turns a
(possibly heuristically reconstructed, e.g. probabilistic entity-resolution) join key into predictive signal:
time since the previous/next event for the same entity, and that entity's mean/std/median inter-event gap
and value, broadcast to every one of its rows. This is the exact feature set IEEE-CIS's 2nd place team built
from their reconstructed transaction ``uid``.

Backend: a fused ``numba.njit`` group-reduce kernel computing mean/std/median for every group in ONE pass,
with a ``per_group_apply``-based numpy fallback. Profiled (``_benchmarks/bench_entity_inter_event.py``):
the natural implementation via ``per_group_apply`` calls ``np.nanmean``/``np.nanstd``/``np.nanmedian`` once
per group — at real-world entity cardinality (many small groups, e.g. 100k+ pseudo-entities) each call pays
full numpy dispatch/masking overhead on a ~10-element array, dominating wall time (26.9s at 100k entities /
1M rows). The fused njit kernel computes all three stats for every group in one contiguous pass with no
per-group numpy dispatch, at any group count/cardinality — see the class docstring for the measured speedup.

Opt-in windowed variant (``window_size=`` / ``window_time=``): the whole-history group stats above are a
single number per entity, constant across all of that entity's rows — a customer whose transaction tempo
recently sped up or slowed down gets the SAME ``group_mean_time_delta`` at every row, diluted by however
much history preceded the regime change. Passing ``window_size`` (trailing K gaps) or ``window_time``
(trailing T time-units) restricts the mean/std to a causal, per-row trailing window ending at that row —
strictly no future leakage, since rows within a group are assumed already in chronological order (the same
assumption ``per_group_shift`` relies on). Median is intentionally not windowed (a sliding-window median
needs an order-statistics structure; mean/std cover the regime-drift use case at O(window) per row).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import numba

    _NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - numba is a core mlframe dependency; exercised only if absent
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:
    from mlframe.core.shared import median_sorted as _median_sorted_njit
    from mlframe._welford_njit import welford_push, welford_std

    @numba.njit(cache=True)
    def _group_mean_std_median_njit(values_sorted: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple:
        """Compute per-group mean, std, and median over sorted values given each group's [start, end) range."""
        n_groups = starts.shape[0]
        means = np.empty(n_groups, dtype=np.float64)
        stds = np.empty(n_groups, dtype=np.float64)
        medians = np.empty(n_groups, dtype=np.float64)
        for g in range(n_groups):
            seg = values_sorted[starts[g] : ends[g]]
            finite = seg[np.isfinite(seg)]
            if finite.size == 0:
                means[g] = np.nan
                stds[g] = np.nan
                medians[g] = np.nan
                continue
            means[g] = finite.mean()
            stds[g] = finite.std() if finite.size > 1 else 0.0
            medians[g] = _median_sorted_njit(finite)
        return means, stds, medians

    @numba.njit(cache=True)
    def _expanding_stats_njit(values_sorted: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple:
        """Per-row mean/std/median over each group's values UP TO AND INCLUDING that row.

        The whole-segment variant gives row 0 a number determined by events that happen later, which cannot exist at
        serving time and flatters any backtest. The running median is read off a Fenwick tree over the ranks of the group's finite values
        (insert and k-th selection are O(log k)), so a group of length k costs O(k log k) instead of the O(k^2) insertion-sorted buffer
        (audit 05-F22); the windowed kernels use ``isfinite`` like the numpy fallbacks, so an inf never poisons a mean/std.
        """
        n = values_sorted.shape[0]
        means = np.full(n, np.nan, dtype=np.float64)
        stds = np.full(n, np.nan, dtype=np.float64)
        medians = np.full(n, np.nan, dtype=np.float64)
        for g in range(starts.shape[0]):
            lo = starts[g]
            hi = ends[g]
            seg = values_sorted[lo:hi]
            order = np.argsort(seg)  # NaN sorts last; inf stays among the sorted block but is excluded below via isfinite
            n_fin = 0
            for j in range(seg.shape[0]):
                if np.isfinite(seg[j]):
                    n_fin += 1
            # rank (1-based, among finite values) of each finite element; sorted_vals[r-1] is its value
            rank = np.zeros(seg.shape[0], dtype=np.int64)
            sorted_vals = np.empty(n_fin, dtype=np.float64)
            r = 0
            for j in range(seg.shape[0]):
                idx = order[j]
                if np.isfinite(seg[idx]):
                    sorted_vals[r] = seg[idx]
                    r += 1
                    rank[idx] = r
            tree = np.zeros(n_fin + 1, dtype=np.int64)
            top = 1
            while top * 2 <= n_fin:
                top *= 2
            count = 0
            total = 0.0
            mean_w = 0.0
            m2 = 0.0
            for i in range(lo, hi):
                v = values_sorted[i]
                if np.isfinite(v):
                    p_ = rank[i - lo]
                    while p_ <= n_fin:
                        tree[p_] += 1
                        p_ += p_ & (-p_)
                    mean_w, m2 = welford_push(count, mean_w, m2, v)
                    count += 1
                    total += v
                if count == 0:
                    continue
                means[i] = total / count
                stds[i] = welford_std(m2, count, 0) if count > 1 else 0.0
                # k-th smallest among inserted values via Fenwick descent
                k1 = (count + 1) // 2
                k2 = count // 2 + 1
                found1 = 0.0
                found2 = 0.0
                for which in range(2):
                    kk = k1 if which == 0 else k2
                    pos = 0
                    step = top
                    while step > 0:
                        nxt = pos + step
                        if nxt <= n_fin and tree[nxt] < kk:
                            pos = nxt
                            kk -= tree[nxt]
                        step //= 2
                    if which == 0:
                        found1 = sorted_vals[pos]
                    else:
                        found2 = sorted_vals[pos]
                medians[i] = found1 if count % 2 == 1 else 0.5 * (found1 + found2)
        return means, stds, medians

    @numba.njit(cache=True)
    def _windowed_stats_by_count_njit(values_sorted: np.ndarray, starts: np.ndarray, ends: np.ndarray, window_size: int) -> tuple:
        """Compute per-row trailing fixed-count window mean/std within each group's sorted range."""
        n = values_sorted.shape[0]
        means = np.full(n, np.nan, dtype=np.float64)
        stds = np.full(n, np.nan, dtype=np.float64)
        for g in range(starts.shape[0]):
            s = starts[g]
            e = ends[g]
            for i in range(s, e):
                lo = i - window_size + 1
                if lo < s:
                    lo = s
                total = 0.0
                cnt = 0
                for j in range(lo, i + 1):
                    v = values_sorted[j]
                    if np.isfinite(v):
                        total += v
                        cnt += 1
                if cnt == 0:
                    continue
                m = total / cnt
                means[i] = m
                if cnt == 1:
                    stds[i] = 0.0
                    continue
                var_sum = 0.0
                for j in range(lo, i + 1):
                    v = values_sorted[j]
                    if np.isfinite(v):
                        var_sum += (v - m) * (v - m)
                stds[i] = np.sqrt(var_sum / cnt)
        return means, stds

    @numba.njit(cache=True)
    def _windowed_stats_by_time_njit(
        values_sorted: np.ndarray, timestamps_sorted: np.ndarray, starts: np.ndarray, ends: np.ndarray, window_time: float
    ) -> tuple:
        """Compute per-row trailing time-windowed mean/std within each group's sorted range.

        Uses a numerically-stable Welford-style incremental mean/M2 with add AND remove steps -- not the raw
        sum/sum-of-squares recurrence (``var = total_sq/cnt - mean**2``), which is prone to catastrophic
        cancellation for larger-magnitude inputs (its own ``if var < 0.0: var = 0.0`` guard was a symptom of
        exactly this). The sibling ``_windowed_stats_by_count_njit`` already uses a genuine two-pass
        mean-then-deviation computation for the same reason; this kernel now matches its precision while
        keeping the amortized O(n)-per-group two-pointer scan (a fixed-count window can afford a full
        re-scan per row; a variable-length time window benefits more from the sliding accumulator).
        """
        # two-pointer sliding window ended by row `i` -- amortized O(n) per group, since `lo` only advances.
        n = values_sorted.shape[0]
        means = np.full(n, np.nan, dtype=np.float64)
        stds = np.full(n, np.nan, dtype=np.float64)
        for g in range(starts.shape[0]):
            s = starts[g]
            e = ends[g]
            lo = s
            cnt = 0
            mean = 0.0
            M2 = 0.0
            for i in range(s, e):
                while lo < i and timestamps_sorted[lo] <= timestamps_sorted[i] - window_time:
                    v_lo = values_sorted[lo]
                    if np.isfinite(v_lo):
                        if cnt == 1:
                            cnt = 0
                            mean = 0.0
                            M2 = 0.0
                        else:
                            new_cnt = cnt - 1
                            delta = v_lo - mean
                            mean = mean - delta / new_cnt
                            M2 = M2 - delta * (v_lo - mean)
                            cnt = new_cnt
                    lo += 1
                v_i = values_sorted[i]
                if np.isfinite(v_i):
                    cnt += 1
                    delta = v_i - mean
                    mean = mean + delta / cnt
                    M2 = M2 + delta * (v_i - mean)
                if cnt == 0:
                    continue
                means[i] = mean
                if cnt == 1:
                    stds[i] = 0.0
                    continue
                var = M2 / cnt
                if var < 0.0:
                    var = 0.0
                stds[i] = np.sqrt(var)
        return means, stds


def _windowed_stats_by_count_py(values_sorted: np.ndarray, starts: np.ndarray, ends: np.ndarray, window_size: int) -> tuple:
    """Pure-numpy fallback for ``_windowed_stats_by_count_njit`` (used only when numba is absent)."""
    n = values_sorted.shape[0]
    means = np.full(n, np.nan, dtype=np.float64)
    stds = np.full(n, np.nan, dtype=np.float64)
    for s, e in zip(starts, ends):
        for i in range(s, e):
            lo = max(s, i - window_size + 1)
            seg = values_sorted[lo : i + 1]
            finite = seg[np.isfinite(seg)]
            if finite.size == 0:
                continue
            means[i] = finite.mean()
            stds[i] = finite.std() if finite.size > 1 else 0.0
    return means, stds


def _windowed_stats_by_time_py(values_sorted: np.ndarray, timestamps_sorted: np.ndarray, starts: np.ndarray, ends: np.ndarray, window_time: float) -> tuple:
    """Pure-numpy fallback for ``_windowed_stats_by_time_njit`` (used only when numba is absent)."""
    n = values_sorted.shape[0]
    means = np.full(n, np.nan, dtype=np.float64)
    stds = np.full(n, np.nan, dtype=np.float64)
    for s, e in zip(starts, ends):
        for i in range(s, e):
            ts_i = timestamps_sorted[i]
            lo = s
            while lo < i and timestamps_sorted[lo] <= ts_i - window_time:
                lo += 1
            seg = values_sorted[lo : i + 1]
            finite = seg[np.isfinite(seg)]
            if finite.size == 0:
                continue
            means[i] = finite.mean()
            stds[i] = finite.std() if finite.size > 1 else 0.0
    return means, stds


def _windowed_group_stats(
    values: np.ndarray,
    timestamps: np.ndarray,
    group_ids: np.ndarray,
    *,
    window_size: Optional[int] = None,
    window_time: Optional[float] = None,
) -> tuple:
    """Causal per-row trailing-window mean/std, ending at each row (row's own value included).

    Exactly one of ``window_size`` (trailing K samples) / ``window_time`` (trailing T time-units) must be
    given. Rows within a group are assumed already in chronological order (same contract as
    ``per_group_shift``/``iter_group_segments``) so the window never reaches into the future.
    """
    from mlframe.feature_engineering.grouped import iter_group_segments

    values_arr = np.ascontiguousarray(values, dtype=np.float64)
    ts_arr = np.ascontiguousarray(timestamps, dtype=np.float64)
    sort_idx, starts, ends = iter_group_segments(group_ids)
    n = values_arr.shape[0]
    values_sorted = values_arr[sort_idx]
    ts_sorted = ts_arr[sort_idx]
    starts64 = starts.astype(np.int64)
    ends64 = ends.astype(np.int64)

    if window_size is not None:
        if _NUMBA_AVAILABLE:
            means_sorted, stds_sorted = _windowed_stats_by_count_njit(values_sorted, starts64, ends64, np.int64(window_size))
        else:
            means_sorted, stds_sorted = _windowed_stats_by_count_py(values_sorted, starts64, ends64, window_size)
    else:
        assert window_time is not None
        if _NUMBA_AVAILABLE:
            means_sorted, stds_sorted = _windowed_stats_by_time_njit(values_sorted, ts_sorted, starts64, ends64, np.float64(window_time))
        else:
            means_sorted, stds_sorted = _windowed_stats_by_time_py(values_sorted, ts_sorted, starts64, ends64, window_time)

    mean_out = np.empty(n, dtype=np.float64)
    std_out = np.empty(n, dtype=np.float64)
    mean_out[sort_idx] = means_sorted
    std_out[sort_idx] = stds_sorted
    return mean_out, std_out


def _broadcast_group_stats(values: np.ndarray, group_ids: np.ndarray, causal: bool = True) -> tuple:
    """Per-group mean/std/median in original row order.

    ``causal=True`` (the default) computes each row's statistics over that entity's values up to and including the
    row - the "whole-history-to-date" the public docstring always promised. ``causal=False`` restores the previous
    whole-segment aggregate, the same number repeated for every row of the entity, which for any row but the last is
    partly determined by events that had not happened yet.
    """
    from mlframe.feature_engineering.grouped import iter_group_segments

    values_arr = np.ascontiguousarray(values, dtype=np.float64)
    sort_idx, starts, ends = iter_group_segments(group_ids)
    n = values_arr.shape[0]

    if _NUMBA_AVAILABLE:
        values_sorted = values_arr[sort_idx]
        mean_out = np.empty(n, dtype=np.float64)
        std_out = np.empty(n, dtype=np.float64)
        median_out = np.empty(n, dtype=np.float64)
        if causal:
            means_rows, stds_rows, medians_rows = _expanding_stats_njit(values_sorted, starts.astype(np.int64), ends.astype(np.int64))
            mean_out[sort_idx] = means_rows
            std_out[sort_idx] = stds_rows
            median_out[sort_idx] = medians_rows
            return mean_out, std_out, median_out
        means, stds, medians = _group_mean_std_median_njit(values_sorted, starts.astype(np.int64), ends.astype(np.int64))
        group_lengths = ends - starts
        group_of_sorted_row = np.repeat(np.arange(starts.shape[0]), group_lengths)
        mean_out[sort_idx] = means[group_of_sorted_row]
        std_out[sort_idx] = stds[group_of_sorted_row]
        median_out[sort_idx] = medians[group_of_sorted_row]
        return mean_out, std_out, median_out

    from mlframe.feature_engineering.grouped import per_group_apply

    def _expanding(seg: np.ndarray, kind: str) -> np.ndarray:
        """Running ``kind`` ('mean' / 'std' / 'median') over every prefix of the segment, NaN while no finite value has been seen yet.

        One pass with a bisect-maintained sorted list and Welford updates instead of re-reducing every prefix (audit 05-F22).
        """
        import bisect

        out = np.full(seg.shape, np.nan, dtype=np.float64)
        sorted_vals: list = []
        mean_w = 0.0
        m2 = 0.0
        for i in range(seg.shape[0]):
            v = float(seg[i])
            if np.isfinite(v):
                bisect.insort(sorted_vals, v)
                delta = v - mean_w
                mean_w += delta / len(sorted_vals)
                m2 += delta * (v - mean_w)
            cnt = len(sorted_vals)
            if cnt == 0:
                continue
            if kind == "mean":
                out[i] = mean_w
            elif kind == "std":
                out[i] = float(np.sqrt(max(m2, 0.0) / cnt))
            else:
                mid = cnt // 2
                out[i] = sorted_vals[mid] if cnt % 2 else 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
        return out

    def _mean_fn(seg: np.ndarray) -> np.ndarray:
        """Broadcast the segment's nan-mean to every row of the segment."""
        return _expanding(seg, "mean") if causal else np.full(seg.shape, np.nanmean(seg))

    def _std_fn(seg: np.ndarray) -> np.ndarray:
        """Broadcast the segment's nan-std to every row of the segment."""
        return _expanding(seg, "std") if causal else np.full(seg.shape, np.nanstd(seg))

    def _median_fn(seg: np.ndarray) -> np.ndarray:
        """Broadcast the segment's nan-median to every row of the segment."""
        return _expanding(seg, "median") if causal else np.full(seg.shape, np.nanmedian(seg))

    return (
        per_group_apply(values_arr, group_ids, _mean_fn),
        per_group_apply(values_arr, group_ids, _std_fn),
        per_group_apply(values_arr, group_ids, _median_fn),
    )


def entity_inter_event_features(
    entity_ids: np.ndarray,
    timestamps: np.ndarray,
    value_col: Optional[np.ndarray] = None,
    *,
    window_size: Optional[int] = None,
    window_time: Optional[float] = None,
    causal: bool = True,
    include_forward_looking: bool = False,
) -> dict[str, np.ndarray]:
    """Time-gap + group-aggregate features keyed by ``entity_ids``.

    Parameters
    ----------
    entity_ids
        ``(n,)`` grouping key (an actual id, or a heuristically reconstructed pseudo-entity key).
    timestamps
        ``(n,)`` numeric timestamp/ordering column aligned to ``entity_ids``. Rows are assumed already
        sorted chronologically within each entity (same contract as ``per_group_shift``).
    value_col
        Optional ``(n,)`` numeric column (e.g. transaction amount) to also aggregate per entity.
    window_size
        Opt-in: restrict the group stats to a causal trailing window of the last K gaps/values ending at
        each row (regime-drift signal a whole-history mean/std washes out — see module docstring). Mutually
        exclusive with ``window_time``. Omit both to keep the default whole-history-to-date behavior.
    window_time
        Opt-in: like ``window_size`` but the window is the trailing T time-units ending at each row's
        timestamp, rather than a fixed event count. Mutually exclusive with ``window_size``.
    causal
        Default ``True``: each row's group statistics cover that entity's events UP TO AND INCLUDING the row, which is
        what the feature names promise and what is reconstructible at serving time. ``False`` restores the previous
        whole-segment aggregate, where an entity with gaps ``[1, 1, 1, 100]`` gave row 0 a mean of 25.75 - a number
        determined by an event three steps in its future, which flatters a backtest and changes with the batch split.
    include_forward_looking
        Opt-in, default ``False``: also emit ``time_to_next_event``, the gap to the entity's NEXT event. Its value is
        the timestamp of an event that has not happened yet at the row's own time, so it is unavailable at serving
        time and highly predictive in a backtest - leakage by construction. It is only for analyses that are
        explicitly retrospective (describing a finished history), never for a model's training frame.

    Returns
    -------
    dict[str, np.ndarray]
        ``time_since_prev_event`` (NaN at each entity's first row — boundaries never bleed across entities, per
        ``per_group_shift``'s contract; with ``include_forward_looking=True`` also ``time_to_next_event``, NaN at each
        entity's last row), plus
        ``group_mean_time_delta`` / ``group_std_time_delta`` / ``group_median_time_delta`` (that entity's
        inter-event-gap statistics to date under the default ``causal=True``; with ``causal=False``, one
        whole-segment value repeated for every row of the entity). When
        ``value_col`` is given, the same three group-aggregate stats are added for it as
        ``group_mean_value`` / ``group_std_value`` / ``group_median_value``. When ``window_size`` or
        ``window_time`` is given, adds causal windowed counterparts ``group_mean_time_delta_windowed`` /
        ``group_std_time_delta_windowed`` (and, with ``value_col``, ``group_mean_value_windowed`` /
        ``group_std_value_windowed``) — a per-row trailing-window mean/std instead of a whole-history one.
    """
    from mlframe.feature_engineering.grouped import per_group_shift

    if window_size is not None and window_time is not None:
        raise ValueError("entity_inter_event_features: pass at most one of window_size / window_time, not both")
    if window_size is not None and window_size < 1:
        raise ValueError(f"entity_inter_event_features: window_size must be >= 1, got {window_size}")
    if window_time is not None and window_time <= 0:
        raise ValueError(f"entity_inter_event_features: window_time must be > 0, got {window_time}")

    ts = np.ascontiguousarray(timestamps, dtype=np.float64)

    prev_ts = per_group_shift(ts, entity_ids, n=1)
    time_since_prev = ts - prev_ts

    mean_dt, std_dt, median_dt = _broadcast_group_stats(time_since_prev, entity_ids, causal=causal)
    out = {
        "time_since_prev_event": time_since_prev,
        "group_mean_time_delta": mean_dt,
        "group_std_time_delta": std_dt,
        "group_median_time_delta": median_dt,
    }

    if value_col is not None:
        mean_v, std_v, median_v = _broadcast_group_stats(value_col, entity_ids, causal=causal)
        out["group_mean_value"] = mean_v
        out["group_std_value"] = std_v
        out["group_median_value"] = median_v

    if include_forward_looking:
        out["time_to_next_event"] = per_group_shift(ts, entity_ids, n=-1) - ts

    if window_size is not None or window_time is not None:
        mean_dt_w, std_dt_w = _windowed_group_stats(time_since_prev, ts, entity_ids, window_size=window_size, window_time=window_time)
        out["group_mean_time_delta_windowed"] = mean_dt_w
        out["group_std_time_delta_windowed"] = std_dt_w

        if value_col is not None:
            mean_v_w, std_v_w = _windowed_group_stats(value_col, ts, entity_ids, window_size=window_size, window_time=window_time)
            out["group_mean_value_windowed"] = mean_v_w
            out["group_std_value_windowed"] = std_v_w

    return out


__all__ = ["entity_inter_event_features"]
