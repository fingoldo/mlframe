"""High-cardinality categorical target-encoding residual transform.

``target_encoding_residual`` removes the per-category level of ``y`` so the downstream model only has to explain the WITHIN-category residual:

    T = y - smoothed_category_mean(cat)
    inverse: y_hat = T_hat + smoothed_category_mean(cat)

The per-category mean is an empirical-Bayes / additive-smoothing estimate that
shrinks each raw category mean toward the global mean by a strength ``a``::

    enc[g] = (sum_y[g] + a * global_mean) / (count[g] + a)

so a tiny category (``count[g] << a``) defaults to the global mean and a large one (``count[g] >> a``) keeps its own mean. Unseen categories at predict time
fall back to the global mean (encoding == ``global_mean``).

LEAKAGE (the cardinal sin). The per-category means are computed TRAIN-ONLY: the wrapper passes only the train rows into ``fit`` and never re-fits at predict. An
in-sample encoding would be optimistic for high-cardinality bases (each train row would see its OWN ``y`` folded into its category mean), so by default the fit
records ``oof_folds`` and a content fingerprint of its (y, category) rows, and a forward on exactly those rows returns OUT-OF-FOLD T (each row encoded from the
other folds). Predict-time inverses, and forwards on any other rows, use the full-train encoding. The smoothing strength ``a`` additionally keeps a tiny
category from overfitting its lone ``y``.

Registered as a GROUPED-style transform (``requires_groups=True``): the category column is threaded through the existing ``group_column`` plumbing as the
``groups`` kwarg, so no new wrapper wiring is needed. ``requires_base=False`` because the encoding is driven entirely by the category labels, not by a numeric
base column.
"""
from __future__ import annotations

from typing import Any, cast

import numpy as np
from mlframe.utils.array_shape import size_of

# Default additive-smoothing strength (pseudo-count toward the global mean). 20 means a category needs ~20 train rows before its own mean dominates the global
# prior -- a conventional empirical-Bayes default that protects tiny levels without over-smoothing well-populated ones. Exposed as a module global so tests /
# callers can override via the ``smoothing`` fit kwarg.
_TARGET_ENCODING_DEFAULT_SMOOTHING: float = 20.0

_TARGET_ENCODING_DEFAULT_OOF_FOLDS: int = 5
"""Folds for the out-of-fold train T (on by default; pass ``oof_folds=None`` to the fit for the in-sample encoding)."""


def _target_encoding_residual_fit(
    y: np.ndarray,
    base: np.ndarray,  # -- unused; encoding is category-driven
    groups: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,  # -- see note below
    smoothing: float = _TARGET_ENCODING_DEFAULT_SMOOTHING,
    oof_folds: int | None = _TARGET_ENCODING_DEFAULT_OOF_FOLDS,
) -> dict[str, Any]:
    """Fit per-category smoothed means on TRAIN rows only.

    Parameters
    ----------
    y
        Training target (1-D, length n).
    base
        Unused placeholder (``requires_base=False``); the encoding is driven by ``groups`` (the category labels), not a numeric base column.
    groups
        Per-row category labels (1-D, length n). Required; raised as ValueError if None (configure ``group_column`` on the wrapper to supply them).
    sample_weight
        Optional non-negative per-row weights. Rows of zero weight are dropped before anything is counted (they move neither a category mean, its count nor the
        global mean); the remaining weights enter the category sums, the pseudo-counts and the global mean. The out-of-fold train encoding is kept only for a fit
        whose kept rows all weigh 1, since it is computed unweighted.
    smoothing
        Additive-smoothing strength ``a`` (pseudo-count toward the global mean). ``a = 0`` is the raw (unsmoothed) category mean; larger ``a`` shrinks small categories
        harder toward the global mean.
    oof_folds
        Out-of-fold folds for the TRAIN T (default 5; ``None`` / ``< 2`` turns it off). A forward on exactly the fit's (y, groups) returns each
        row's T against an encoding computed without its own fold, so no train row's own y is folded into its own encoding (the in-sample
        encoding shrank every train T toward 0 by the row's own share, 1/(count + a) of it, relative to the T of an unseen row of the same
        category). Every other forward, and every inverse, uses the full-train encoding.

    Returns
    -------
    dict with keys:
    - ``global_mean``: float -- train mean of ``y`` (fallback for unseen cats).
    - ``encoding``: dict[str(label) -> float] -- smoothed per-category mean. Keys are ``str(label)`` for JSON-serialisability (mirrors the grouped transform's
      ``per_group_*`` dicts).
    - ``smoothing``: float -- the ``a`` actually used (diagnostic).
    """
    if groups is None:
        raise ValueError(
            "target_encoding_residual requires a 1-D ``groups`` array of "
            "per-row category labels (configure ``group_column`` on the "
            "wrapper). The category column carries the high-cardinality levels."
        )
    y_f = np.asarray(y, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups).reshape(-1)
    if len(groups) != len(y_f):
        raise ValueError(f"target_encoding_residual: groups has {len(groups)} rows but y " f"has {len(y_f)} rows.")
    a = float(smoothing)
    if not np.isfinite(a) or a < 0.0:
        raise ValueError(f"target_encoding_residual: smoothing must be a finite non-negative " f"float, got {smoothing!r}.")
    w: np.ndarray | None = None
    y_batch, groups_batch = y_f, groups  # the whole batch forward will be handed back, zero-weight rows included
    dropped_rows: np.ndarray | None = None
    if sample_weight is not None:
        w_all = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if len(w_all) != len(y_f):
            raise ValueError(f"target_encoding_residual: sample_weight has {len(w_all)} rows but y has {len(y_f)} rows.")
        kept = w_all > 0.0
        if not kept.all():
            dropped_rows = np.flatnonzero(~kept).astype(np.int64)
        y_f, groups, w = y_f[kept], groups[kept], w_all[kept]
        if np.all(w == 1.0):
            w = None
    if w is None:
        global_mean = float(np.mean(y_f)) if len(y_f) > 0 else 0.0
    else:
        global_mean = float(np.dot(w, y_f) / w.sum()) if len(y_f) > 0 else 0.0

    # Group-wise sum + count in one pass via np.unique inverse-index scatter-add.
    from . import _unique_group_labels
    unique_groups, inverse_idx = _unique_group_labels(groups)
    if w is None:
        counts = np.bincount(inverse_idx, minlength=len(unique_groups)).astype(np.float64)
        sums = np.bincount(inverse_idx, weights=y_f, minlength=len(unique_groups))
    else:
        counts = np.bincount(inverse_idx, weights=w, minlength=len(unique_groups)).astype(np.float64)
        sums = np.bincount(inverse_idx, weights=w * y_f, minlength=len(unique_groups))
    # Empirical-Bayes additive smoothing toward the global mean.
    smoothed = (sums + a * global_mean) / (counts + a)
    # Canonical keys so int<->float dtype drift between fit and predict cannot silently miss every category and collapse to the global mean (see
    # _canonical_group_key). ``str`` alone made ``1`` and ``1.0`` distinct keys.
    from . import _canonical_group_key

    encoding: dict[str, float] = {_canonical_group_key(g): float(v) for g, v in zip(unique_groups, smoothed)}
    params: dict[str, Any] = {
        "global_mean": global_mean,
        "encoding": encoding,
        "smoothing": a,
    }
    k = int(oof_folds) if oof_folds is not None else 0
    if k >= 2 and y_f.size >= 2 * k and w is None:
        params["oof_folds"] = k
        # Fingerprint the batch as forward receives it (zero-weight rows included); hashing the kept rows only never matched, so a zero-weighted fit silently
        # encoded its own training rows in-sample. The dropped positions let forward rebuild the out-of-fold encoding on exactly the rows the fit used.
        batch_uniq, batch_inverse = _unique_group_labels(groups_batch)
        params["train_fingerprint"] = _train_fingerprint(y_batch, batch_uniq, batch_inverse)
        if dropped_rows is not None:
            params["oof_dropped_rows"] = dropped_rows
    return params


def _train_fingerprint(y_f: np.ndarray, uniq: np.ndarray, inverse_idx: np.ndarray) -> str:
    """Content hash of the fit's (y, category) rows, so a forward can recognise the exact training batch it must encode out-of-fold."""
    import hashlib
    from . import _canonical_group_key
    h = hashlib.blake2b(digest_size=16)
    # Hash the existing buffer instead of a second copy of the whole column: same bytes, same digest.
    from mlframe._array_buffer import array_buffer

    h.update(array_buffer(np.ascontiguousarray(y_f, dtype=np.float64)))
    h.update(array_buffer(np.ascontiguousarray(inverse_idx, dtype=np.int64)))
    h.update("\x1f".join(_canonical_group_key(g) for g in uniq.tolist()).encode("utf-8"))
    return h.hexdigest()


def _oof_encoding(y_f: np.ndarray, inverse_idx: np.ndarray, n_cats: int, a: float, k: int) -> np.ndarray:
    """Per-row out-of-fold smoothed category mean: fold ``i % k`` rows are encoded from the other folds' sums/counts and their global mean."""
    n = y_f.size
    fold = np.arange(n, dtype=np.int64) % k
    tot_s = np.bincount(inverse_idx, weights=y_f, minlength=n_cats)
    tot_c = np.bincount(inverse_idx, minlength=n_cats).astype(np.float64)
    cell = fold * n_cats + inverse_idx
    fold_s = np.bincount(cell, weights=y_f, minlength=k * n_cats)
    fold_c = np.bincount(cell, minlength=k * n_cats).astype(np.float64)
    fold_ys = np.bincount(fold, weights=y_f, minlength=k)
    fold_n = np.bincount(fold, minlength=k).astype(np.float64)
    out_n = n - fold_n
    gm_out = np.where(out_n > 0, (y_f.sum() - fold_ys) / np.maximum(out_n, 1.0), 0.0)
    s_out = tot_s[inverse_idx] - fold_s[cell]
    c_out = tot_c[inverse_idx] - fold_c[cell]
    g = gm_out[fold]
    den = c_out + a
    return np.where(den > 0, (s_out + a * g) / np.where(den > 0, den, 1.0), g)


def _category_encoding_lookup(
    groups: np.ndarray, params: dict[str, Any],
) -> np.ndarray:
    """Map each row's category label to its smoothed mean.

    Unseen categories (absent from the train-fitted ``encoding``) fall back to the global mean. Returns a length-n float64 array.

    Vectorised: the per-row Python ``dict.get`` loop is O(n) Python frames and
    dominated the fit hotpath (cProfile n=200k: 1.77/2.05s = 86%). We instead deduplicate the row labels with ``np.unique(return_inverse=True)`` -- a single C pass
    -- look the smoothed mean up ONCE per DISTINCT label (the dict has at most n_categories entries, not n rows), then scatter back via the inverse index. ~30x
    faster at n=200k since distinct labels << rows.
    """
    encoding: dict[str, float] = params["encoding"]
    global_mean = float(params["global_mean"])
    groups = np.asarray(groups).reshape(-1)
    if groups.size == 0:
        return np.empty(0, dtype=np.float64)
    from . import _unique_group_labels
    uniq, inverse_idx = _unique_group_labels(groups)
    # One dict lookup per DISTINCT label (unseen -> global mean fallback). Canonical key matches the fit-side keying so an int->float dtype shift at predict does not
    # miss every category and silently fall back to global mean.
    from . import _canonical_group_key
    uniq_enc = np.fromiter(
        (encoding.get(_canonical_group_key(g), global_mean) for g in uniq),
        dtype=np.float64,
        count=len(uniq),
    )
    return cast(np.ndarray, uniq_enc[inverse_idx])


def _target_encoding_residual_forward(
    y: np.ndarray, base: np.ndarray, params: dict[str, Any],
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """T = y - smoothed_category_mean(cat); out-of-fold encoding when (y, groups) is exactly the fit's training batch (see ``oof_folds``)."""
    if groups is None:
        raise ValueError("target_encoding_residual.forward: groups kwarg is required.")
    y_f = np.asarray(y, dtype=np.float64).reshape(-1)
    fp = params.get("train_fingerprint")
    if fp is not None and y_f.size == size_of(groups):
        from . import _unique_group_labels
        uniq, inverse_idx = _unique_group_labels(np.asarray(groups).reshape(-1))
        if _train_fingerprint(y_f, uniq, inverse_idx) == fp:
            dropped = params.get("oof_dropped_rows")
            if dropped is None:
                enc = _oof_encoding(y_f, inverse_idx, uniq.size, float(params["smoothing"]), int(params["oof_folds"]))
                return np.asarray(y_f - enc)
            # zero-weight rows carried no mass in the fit: they get the full-train encoding, the kept rows are encoded out of fold among themselves
            kept = np.ones(y_f.size, dtype=bool)
            kept[np.asarray(dropped, dtype=np.int64)] = False
            enc = _category_encoding_lookup(groups, params)
            k_uniq, k_inverse = _unique_group_labels(np.asarray(groups).reshape(-1)[kept])
            enc[kept] = _oof_encoding(y_f[kept], k_inverse, k_uniq.size, float(params["smoothing"]), int(params["oof_folds"]))
            return np.asarray(y_f - enc)
    enc = _category_encoding_lookup(groups, params)
    return np.asarray(y_f - enc)


def _target_encoding_residual_inverse(
    t_hat: np.ndarray, base: np.ndarray, params: dict[str, Any],
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """y_hat = T_hat + smoothed_category_mean(cat). Unseen cats -> global mean."""
    if groups is None:
        raise ValueError("target_encoding_residual.inverse: groups kwarg is required.")
    enc = _category_encoding_lookup(groups, params)
    return np.asarray(np.asarray(t_hat, dtype=np.float64).reshape(-1) + enc)


def _target_encoding_residual_domain(
    y: np.ndarray | None, base: np.ndarray,
) -> np.ndarray:
    """Valid rows: finite y (base is unused). At predict (y is None) every row is in-domain -- unseen categories are handled by the global-mean fallback, not by the
    domain mask."""
    if y is None:
        n = len(base) if hasattr(base, "__len__") else 1
        return np.ones(n, dtype=bool)
    return cast("np.ndarray", np.isfinite(np.asarray(y, dtype=np.float64).reshape(-1)))
