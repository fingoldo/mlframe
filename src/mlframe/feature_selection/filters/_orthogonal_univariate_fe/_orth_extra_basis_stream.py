"""The extra-basis decision in blocks of source columns, for a frame whose legs would not fit the host memory at once.

``hybrid_orth_extra_basis_fe_with_recipes`` builds every spline / Fourier / chirp / wavelet leg of every source column on the decision rows, scores them all and
keeps a handful. The legs are about fourteen double columns a source column, so 10000 columns of a 30000-row decision subsample are some 34 GB: the 100000 x 10000
fit ran out of host memory in the Fourier fill. Here the columns go in blocks: each block's legs are built and scored, and only the score rows and the fit metadata
stay. Everything the decision reads across columns is taken over the whole column list first (the collinear-source dedup and the relevance cap of the adaptive
detector), the per-column steps (legs, their MI and the raw baselines) do not depend on the other columns, and the score rows are put back in leg order before the
single sort, so the score table, the floor and the winners are those of the one-pass decision. The winners' values are then built again from their own source columns.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import pandas as pd

from .._feature_engineering_mem_budget import host_share_bytes

logger = logging.getLogger(__name__)

__all__ = ["decide_in_column_blocks", "stream_block_cols", "winner_legs"]

BLOCK_COLS: Optional[int] = None
"""Source columns of one block when set (tests set it to stream a small frame); ``None`` sizes the blocks from the memory available."""
_BYTES_PER_LEG_ROW = 8 * 14
"""Host bytes the legs of one source column take per decision row (about fourteen double columns, as ``_extra_basis_peak_bytes`` counts them)."""
_BLOCK_CAP_BYTES = 2 << 30
_BLOCK_SHARE = 0.25
_WHOLE_SHARE = 0.5


def stream_block_cols(n_rows: int, n_cols: int) -> Optional[int]:
    """Source columns a block may hold, or ``None`` when the legs of all ``n_cols`` columns fit half of the memory available now (the one-pass decision runs)."""
    if BLOCK_COLS is not None:
        return max(1, int(BLOCK_COLS))
    per_col = max(1, int(n_rows) * _BYTES_PER_LEG_ROW)
    if per_col * int(n_cols) <= host_share_bytes(1 << 50, _WHOLE_SHARE):
        return None
    return max(1, host_share_bytes(_BLOCK_CAP_BYTES, _BLOCK_SHARE) // per_col)


def _raw_names_for(block: Sequence[str], raw_cols: Sequence[str]) -> list:
    """The raw columns the scorer must know to resolve the sources of ``block``'s legs: the block itself and every raw name that extends a block name past a ``"__"``
    boundary (the longest raw prefix of a leg name is its source, see ``_source_from_engineered_name``)."""
    wanted = set(block)
    extra = []
    for r in raw_cols:
        if r in wanted or "__" not in r:
            continue
        parts = r.split("__")
        if any("__".join(parts[:i]) in wanted for i in range(1, len(parts))):
            extra.append(r)
    return [c for c in raw_cols if c in wanted] + extra


def decide_in_column_blocks(X: pd.DataFrame, y: Any, raw_X: pd.DataFrame, cols: Optional[Sequence[str]], block_cols: int, *, nbins: int, gen_kwargs: dict) -> "tuple[pd.DataFrame, dict, set, Any]":
    """``(scores, meta, emitted names, adaptive_allowed)`` of the extra-basis decision on ``X`` taken ``block_cols`` source columns at a time; ``gen_kwargs`` are the
    keyword arguments of ``generate_extra_basis_features`` (no ``cols``)."""
    from . import score_features_by_mi_uplift
    from ._extra_basis_legs_batch import DeferredLegs
    from ._orth_extra_basis_fe_generate import _adaptive_cols_by_relevance, _adaptive_target, _extra_basis_source_cols, _legs_scored_on_device, generate_extra_basis_features

    src = _extra_basis_source_cols(X, cols, True, 0.999)
    y_adapt = _adaptive_target(y, len(X), bool(gen_kwargs.get("fourier_adaptive")) or bool(gen_kwargs.get("fourier_chirp")))[0]
    allowed = _adaptive_cols_by_relevance(X, src, y_adapt, gen_kwargs.get("max_adaptive_cols"))
    raw_cols = list(raw_X.columns)
    meta: dict = {}
    parts: list = []
    emitted: set = set()
    logger.info("extra-basis decision in blocks of %d source columns (%d columns, %d rows)", block_cols, len(src), len(X))
    for start in range(0, len(src), block_cols):
        block = src[start : start + block_cols]
        block_raw = raw_X[_raw_names_for(block, raw_cols)]
        deferred = DeferredLegs() if _legs_scored_on_device(block_raw) else None
        engineered, block_meta = generate_extra_basis_features(X, cols=block, dedup_collinear_sources=False, adaptive_allowed=allowed, deferred_legs=deferred, y=y, **gen_kwargs)
        if engineered.empty:
            continue
        fill = None if deferred is None else (lambda d=deferred, e=engineered: d.fill(e))
        scores = score_features_by_mi_uplift(block_raw, engineered, y, nbins=nbins, meta=block_meta, fill_deferred=fill)
        order = {nm: j for j, nm in enumerate(engineered.columns)}
        parts.append(scores.iloc[scores["engineered_col"].map(order).argsort(kind="stable")])  # back in leg order: the single sort below sees the one-pass rows
        emitted.update(engineered.columns)
        meta.update(block_meta)
        if deferred is not None:
            deferred.release()
        del engineered
    if not parts:
        return pd.DataFrame(columns=["engineered_col", "source_col", "baseline_mi", "engineered_mi", "uplift"]), meta, emitted, allowed
    scores = pd.concat(parts, ignore_index=True).sort_values("uplift", ascending=False).reset_index(drop=True)
    return scores, meta, emitted, allowed


def winner_legs(X: pd.DataFrame, y: Any, keep: Sequence[str], scores: pd.DataFrame, allowed: Any, gen_kwargs: dict) -> pd.DataFrame:
    """The values of the ``keep`` legs on ``X``: the legs of their source columns built again (the same per-column build as in the blocks)."""
    from ._orth_extra_basis_fe_generate import generate_extra_basis_features

    source = dict(zip(scores["engineered_col"], scores["source_col"]))
    cols = list(dict.fromkeys(source[nm] for nm in keep))
    engineered, _ = generate_extra_basis_features(X, cols=cols, dedup_collinear_sources=False, adaptive_allowed=allowed, y=y, **gen_kwargs)
    return engineered[list(keep)]
