"""``sibling_group_cold_start_fill``: fall back to the nearest ordered sibling group's last value.

Source: dd_2nd_power-laws-forecasting.md, Future Steps -- "when a ForecastId has entirely missing values,
fall back to the last available value from the previous ForecastId rather than simple mean imputation." A
group with ZERO history offers no within-group statistic to impute from; mlframe's existing
``regime_conditioned_median_fill`` falls back to the GLOBAL median for such groups, discarding any
information about where that group sits in a meaningful sibling ordering (e.g. sequential ForecastIds sharing
a regime). Borrowing the nearest PRECEDING sibling group's last known value is a much closer cold-start proxy
whenever such an ordering exists and groups are locally similar.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def sibling_group_cold_start_fill(
    df: pd.DataFrame,
    group_col: str,
    order_col: str,
    value_col: str,
    fallback_value: Optional[float] = None,
    interpolate: bool = False,
) -> pd.Series:
    """Per-row value: the row's own group's last known value, or (if the whole group is missing) a value
    borrowed from its known sibling groups, ordered by ``order_col``.

    Caller contract (audit 26-F9): "last known" is the group's last non-null value in ROW order, not in ``order_col`` order. For a
    partially-missing group that value can come from a LATER row in time, so apply the result only to all-null groups (fill the
    missing cells of the entirely-empty groups); filling a partially-missing group's gaps with it leaks the future.

    Parameters
    ----------
    df
        Source frame.
    group_col
        Column identifying the group (e.g. a ForecastId).
    order_col
        Column giving a sortable ordering across DISTINCT groups (e.g. a group-level sequence id or the
        group's first-seen timestamp) -- groups are visited in ascending order of this column.
    value_col
        The value column to fill.
    fallback_value
        Used for groups with no preceding non-empty sibling at all (e.g. the very first group). Defaults to
        the overall non-null mean of ``value_col``.
    interpolate
        Default False, preserving the original forward-fill-only behavior. When True, an entirely-missing
        group that is sandwiched between a known PRECEDING sibling and a known FOLLOWING sibling gets a
        linear interpolation between the two, weighted by each sibling's distance in the ordering -- a
        strictly better estimate than pure forward-fill for a smoothly-drifting series. Groups with only a
        preceding known sibling (e.g. those at the tail) still fall back to pure forward-fill, matching the
        interpolate=False behavior.

    Returns
    -------
    pd.Series
        One value per row: the row's group's last known value if the group has ANY history, else a value
        borrowed from its known sibling group(s) per the rules above.
    """
    group_order = df.groupby(group_col, sort=False)[order_col].first().sort_values()
    ordered_groups = group_order.index.to_numpy()

    # pandas' native groupby `.last()` already returns each group's last NON-NULL value (NaN only if the
    # WHOLE group is null) via a single vectorized C-level pass -- the prior `.apply(lambda s: ...)` ran one
    # Python callback PER GROUP (measured as the dominant cost: 457s cProfile / 166s wall at 50000 groups x20
    # calls), the classic per-group-Python-callback anti-pattern this codebase avoids elsewhere.
    last_known_per_group = df.groupby(group_col, sort=False)[value_col].last()
    last_known_per_group = last_known_per_group.reindex(ordered_groups)

    global_fallback = float(fallback_value) if fallback_value is not None else float(df[value_col].dropna().mean())

    if interpolate:
        # order_col-VALUE distance weighting (not positional rank): siblings are generally NOT equally
        # spaced in order_col (e.g. groups at order=(0, 1, 100)), so interpolating over a reset positional
        # index would place a missing group's fill value at the positional midpoint between its neighbors
        # regardless of how close it actually sits to either one. Re-index by the real order_col value
        # (group_order is already sorted ascending, in the same order as ordered_groups/last_known_per_group)
        # and use method="index" so pandas weights by that value's distance, not its rank. Bfill/ffill the tails.
        order_values = group_order.to_numpy()
        filled_per_group = last_known_per_group.copy()
        # `method="index"` needs a NUMERIC (or datetime), strictly-ordered, UNIQUE index -- none of which the
        # documented contract for `order_col` guarantees: it blesses "a sortable ordering across DISTINCT
        # groups", which a quarter label like "2024Q1" satisfies while producing an object index that raises,
        # and two groups sharing an order value produce a duplicate index where the distance weighting the
        # comment above justifies is undefined. Fall back to positional interpolation in those cases, with a
        # warning, rather than raising or silently weighting by something meaningless.
        _order_dtype = np.asarray(order_values).dtype
        _numeric_order = True if np.issubdtype(_order_dtype, np.number) else np.issubdtype(_order_dtype, np.datetime64)
        _unique_order = pd.Index(order_values).is_unique
        if _numeric_order and _unique_order:
            filled_per_group.index = order_values
            filled_per_group = filled_per_group.interpolate(method="index", limit_area="inside")
            filled_per_group.index = last_known_per_group.index
        else:
            logger.warning(
                "sibling_group_cold_start_fill: order_col values are %s%s, so distance weighting by order value "
                "is not available; interpolating by POSITION instead (equal spacing assumed).",
                "non-numeric" if not _numeric_order else "numeric",
                "" if _unique_order else " and non-unique",
            )
            filled_per_group = filled_per_group.interpolate(method="linear", limit_area="inside")
        filled_per_group = filled_per_group.ffill().fillna(global_fallback)
    else:
        # forward-fill across groups in sibling order: an entirely-missing group borrows the nearest
        # PRECEDING group's last known value.
        filled_per_group = last_known_per_group.ffill().fillna(global_fallback)

    # Rows whose group key is NaN are dropped by groupby and map to NaN; give them the global fallback too.
    return df[group_col].map(filled_per_group).fillna(global_fallback)


__all__ = ["sibling_group_cold_start_fill"]
