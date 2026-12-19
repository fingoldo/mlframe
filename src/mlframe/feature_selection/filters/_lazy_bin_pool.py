"""Bin codes of lazy engineered columns, kept in place of their values (``MLFRAME_FE_LAZY_BIN_POOL``).

A :class:`~._lazy_engineered.LazyEngineeredColumn` that carries its decision subsample (the row index and the float32 values of the recipe on those rows) can answer the discretisation of the fit
without its full-length values: the edges are those of the fit's binning spec computed on the subsample values (with the bin count of the spec's rule evaluated at the full row count), and the codes of
every row are made by replaying the recipe in row blocks, so no full float copy of the column exists. The codes are int8 (int16 above 127 bins): a quarter of the float32 column.

Only the partition schemes (``quantile`` / ``uniform``) with the ``rice_capped``, ``sturges`` or ``fixed`` count rules are served, and only for a column whose values are all finite and whose subsample
holds more distinct values than the low-cardinality cut of ``per_feature_edges`` (a column below it gets midpoint edges there); anything else is declined and read the usual way.

The codes differ from those of the full-values path wherever the subsample quantiles differ from the full-data ones: that is the design (edges from the decision subsample), and the selection on small
fits is compared in the tests.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from mlframe._finite import all_finite

from mlframe.utils.env_flags import env_flag

#: Rows replayed at once when the codes of a column are made (a float32 block of 256 KB).
BLOCK_ROWS = 65_536
#: The count rules whose bin count depends on the row count alone (evaluated at the full row count; the edges then come from the subsample).
POOLED_RULES = ("rice_capped", "sturges", "fixed")


def bin_pool_enabled() -> bool:
    """Whether lazy engineered columns keep their subsample and answer the discretisation with stored codes (``MLFRAME_FE_LAZY_BIN_POOL``, on by default)."""
    return env_flag("MLFRAME_FE_LAZY_BIN_POOL", True)


def pool_spec_key(binning: Any, binning_kwargs: "Optional[dict]", missing_strategy: str) -> "Optional[tuple]":
    """The key of the codes a binning request asks for, or ``None`` when the request is not one the pool serves (a supervised scheme, a rule that reads the values, the fixed-count discretiser)."""
    del missing_strategy  # a pooled column has no missing value, so the strategy does not change its codes
    if binning is None or getattr(binning, "is_fixed", False) or getattr(binning, "supervised", True):
        return None
    if binning.edge_method != "partition" or binning.rule not in POOLED_RULES:
        return None
    kw = {**binning.edge_kwargs(), **dict(binning_kwargs or {})}
    return (
        str(kw["partition"]), str(kw["count_rule"]), int(kw.get("nbins_cap", binning.cap)), int(kw.get("fixed_nbins", binning.fixed_nbins)),
        float(kw.get("qs_alpha", 0.30)), int(kw.get("low_card_cap", 32)),
    )


def _n_bins_at(rule: str, n: int, cap: int, fixed_nbins: int, alpha: float) -> int:
    """The bin count of ``rule`` at ``n`` finite rows (the count ``edges_partition`` would pick on the full column)."""
    from ._adaptive_nbins import rice_capped_nbins, sturges_nbins

    if rule == "rice_capped":
        return int(rice_capped_nbins(n, alpha, cap))
    if rule == "sturges":
        return int(min(sturges_nbins(n), int(cap)))
    return int(fixed_nbins)


def pool_edges(sub_values: np.ndarray, n_rows: int, key: tuple) -> "Optional[np.ndarray]":
    """Inner edges of the spec ``key`` from the subsample values, the count taken at ``n_rows``; ``None`` when the column is declined (non-finite or low-cardinality subsample)."""
    from ._adaptive_nbins_ktc import edges_from_quantiles_auto, edges_from_uniform_auto

    partition, rule, cap, fixed_nbins, alpha, low_card_cap = key
    if sub_values.size == 0 or not all_finite(sub_values):
        return None
    if int(np.unique(sub_values).size) <= int(low_card_cap):
        return None
    n_bins = _n_bins_at(rule, int(n_rows), int(cap), int(fixed_nbins), float(alpha))
    edges = edges_from_quantiles_auto(sub_values, n_bins) if partition == "quantile" else edges_from_uniform_auto(sub_values, n_bins)
    return np.asarray(edges, dtype=np.float64)  # Intentional float64: bin-edge contract of the discretiser


def code_dtype(n_edges: int) -> type:
    """int8 for at most 127 bins, else int16."""
    return np.int8 if n_edges + 1 <= np.iinfo(np.int8).max else np.int16


def stream_codes(block_replay: Any, n_rows: int, edges: np.ndarray, block_rows: int = BLOCK_ROWS) -> "Optional[np.ndarray]":
    """The codes of every row (``searchsorted(edges, v, 'right')``, what the discretiser writes) made block by block from ``block_replay(start, stop)``; ``None`` when a block holds a non-finite value."""
    codes: np.ndarray = np.empty(int(n_rows), dtype=code_dtype(int(edges.size)))
    for start in range(0, int(n_rows), int(block_rows)):
        stop = min(int(n_rows), start + int(block_rows))
        block = np.asarray(block_replay(start, stop), dtype=np.float32).reshape(-1)
        if block.shape[0] != stop - start:
            raise ValueError(f"a lazy engineered column replayed to {block.shape[0]} rows for the block {start}:{stop}")
        if not all_finite(block):
            return None
        codes[start:stop] = np.searchsorted(edges, block.astype(np.float64), side="right")  # Intentional float64: the discretiser compares the float32 values to double edges
    return codes
