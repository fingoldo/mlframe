"""Formal Concept Analysis closed itemsets as equivalence-class features.

Iter 100 mechanism. Agent A #5 ranked. Diabetes small balanced binary target.

Discretize X to boolean attributes (above/below median per feature), compute top-K closed concepts
via `concepts` library, emit membership in each concept's extent as a categorical feature.
"""
from __future__ import annotations

from typing import Any
import logging
import numpy as np
import polars as pl
from ._utils import require_seed, validate_numeric_input

logger = logging.getLogger(__name__)


def enumerate_closed_concepts(bools: np.ndarray, max_concepts: int) -> tuple[list[tuple[int, tuple[int, ...]]], bool]:
    """Ganter's NextClosure over a boolean (objects x attributes) context, stopping after ``max_concepts`` concepts.

    Returns ``([(extent_size, intent_attribute_indices), ...], truncated)``. Extents/intents are Python-int bitsets, so each closure is O(d + n) big-int ANDs.
    """
    bools = np.asarray(bools, dtype=bool)
    n, d = bools.shape
    full_objs = (1 << n) - 1
    full_attrs = (1 << d) - 1
    ext_attr = [sum(1 << i for i in np.flatnonzero(bools[:, j])) for j in range(d)]
    row_attrs = [sum(1 << j for j in np.flatnonzero(bools[i])) for i in range(n)]

    def closure(attrs: int) -> tuple[int, int]:
        """Return the (extent, intent) bitsets of the closure of an attribute set."""
        ext = full_objs
        for j in range(d):
            if (attrs >> j) & 1:
                ext &= ext_attr[j]
        intent = full_attrs
        for i in range(n):
            if (ext >> i) & 1:
                intent &= row_attrs[i]
        return ext, intent

    out: list[tuple[int, tuple[int, ...]]] = []
    ext, cur = closure(0)
    while True:
        out.append((bin(ext).count("1"), tuple(j for j in range(d) if (cur >> j) & 1)))
        if len(out) >= max_concepts:
            return out, True
        for i in range(d - 1, -1, -1):
            if (cur >> i) & 1:
                continue
            low = (1 << i) - 1
            b_ext, b_int = closure((cur & low) | (1 << i))
            if (b_int & low) == (cur & low):
                ext, cur = b_ext, b_int
                break
        else:
            return out, False


def compute_fca_closed_concepts_features(
    X_train: Any, y_train: Any, X_query: Any=None, splitter: Any=None, *, seed: int,
    top_k: int=8, max_concepts: int=50000, column_prefix: str="fca", dtype: type=np.float32,
) -> pl.DataFrame:
    """Formal Concept Analysis membership features: emits per-query indicators for the top-K closed concepts
    (by extent size) of a boolean context built from median-thresholded train attributes, plus n_matched
    and n_concepts summary columns. top_k + 2 features total.

    There is no ``standardize`` or ``task`` parameter: every attribute is boolean-thresholded against its own per-column median
    (``x_j > median(x_j)``), a monotonic, scale-invariant comparison, so rescaling X cannot change the concepts, and the
    construction never reads the task.
    """
    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)
    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    n_features_out = top_k + 2

    def _process(Xt, Xq, y_t):
        """Build the FCA context from a 200-row subsample of Xt, extract the top-K closed concepts, and score the query rows against each concept's intent."""
        medians = np.median(Xt, axis=0)
        # Boolean attributes: x_j > median(x_j)
        bool_train = (Xt > medians).astype(bool)
        bool_query = (Xq > medians).astype(bool)
        # For practicality on N=4000: sample down to 200 train rows for FCA (concept lattice is exponential)
        n_sample = min(200, Xt.shape[0])
        rng = np.random.default_rng(int(seed))
        sample_idx = rng.choice(Xt.shape[0], n_sample, replace=False)
        # Bounded NextClosure enumeration of the closed concepts (06-F9): the lattice size is exponential in d, so it stops after ``max_concepts``.
        all_concepts, truncated = enumerate_closed_concepts(bool_train[sample_idx], max_concepts)
        if truncated:
            logger.warning("fca_closed_concepts: more than %d closed concepts; the lattice was truncated (top-%d selection is approximate).", max_concepts, top_k)
        # Concepts: take top K by extent size (most common). Secondary content key (the intent tuple) breaks equal-extent-size ties by content.
        all_concepts = [(n_ext, intent) for n_ext, intent in all_concepts if 0 < n_ext < n_sample]
        all_concepts.sort(key=lambda x: (-x[0], tuple(sorted(f"f{j}" for j in x[1]))))
        top_concepts = all_concepts[:top_k]
        # Evaluate concept-membership on query rows (does query row satisfy concept's intent?)
        top_indicators_q = np.zeros((Xq.shape[0], top_k), dtype=np.float32)
        for k, (_extent, intent) in enumerate(top_concepts):
            if not intent:
                top_indicators_q[:, k] = 1.0
                continue
            intent_features = list(intent)
            mask = np.all(bool_query[:, intent_features], axis=1).astype(np.float32)
            top_indicators_q[:, k] = mask
        n_matched = top_indicators_q.sum(axis=1).astype(np.float32)
        return np.column_stack([top_indicators_q, n_matched, np.full(Xq.shape[0], float(len(top_concepts)), dtype=np.float32)])

    def _make_df(feats):
        """Assign column names to the per-concept indicator, n_matched, and n_concepts feature slots."""
        cols = {}
        for k in range(top_k):
            cols[f"{column_prefix}_concept{k}"] = feats[:, k].astype(dtype, copy=False)
        cols[f"{column_prefix}_n_matched"] = feats[:, top_k].astype(dtype, copy=False)
        cols[f"{column_prefix}_n_concepts"] = feats[:, top_k + 1].astype(dtype, copy=False)
        return cols

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        return pl.DataFrame(_make_df(_process(X_train_f, Xq, y_train_f)))
    if splitter is None:
        raise ValueError("Mode A requires splitter.")
    n_train = X_train_f.shape[0]
    out: np.ndarray = np.full((n_train, n_features_out), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_train_f)):
        out[val_idx] = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx]).astype(dtype, copy=False)
        logger.info("fca_closed_concepts: fold %d done", fold_idx + 1)
    return pl.DataFrame(_make_df(out))
