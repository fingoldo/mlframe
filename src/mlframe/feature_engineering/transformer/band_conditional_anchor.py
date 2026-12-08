"""Band-conditional anchor attention: M sub-anchors per y-quintile band.

Iter 59 mechanism. Hybrid of iter 53 (global K-means anchors, CB PR_AUC record-holder +8.41%) +
iter 57/58 (target-aware band centroids).

Mechanism (regression):
1. Split y into 5 quintile bands (or 2 bands binary pos/neg).
2. Per band b: fit K-means with M=4 anchors on X rows in that band → 5×4 = 20 band-tagged anchors total.
3. Each anchor a carries: position μ_a, parent_band_index b_a, parent-band y_mean, parent-band y_std.
4. Per query: softmax(−||q − μ_a||² / temp) over all 20 anchors.
5. Aggregate two ways:
   - flat: agg_y_mean = Σ_a weight_a × parent_band_y_mean_a (= "smooth band membership via fine spatial anchors")
   - per-band: sum weights within each band → band_mass_b (5 values)
6. Output: 20 attention weights + entropy + flat_agg_y_mean + flat_agg_y_std + 5 band-masses + argmax_anchor + argmax_band
   = 30 features regression / 16 binary (8 anchors).

Why this is structurally new:
- Iter 53: global K-means anchors — fine spatial structure but **target-agnostic**.
- Iter 57: band centroids — target-aware but **only 5 coarse anchors**.
- Iter 58: same as 57 but 3 temperatures — same coarse spatial resolution.
- Iter 59: 20 anchors with **band-context labels** → fine spatial AND target-aware simultaneously.

Captures "in which y-band do my nearest training neighbours live, AND which spatial sub-region of that band".

Leakage discipline: bands + per-band K-means + per-band y-stats computed per fold from train-fold rows only.

Cost: K-means × 5 bands at M=4 anchors ~ trivial (~10ms per fold). Distance matrix 20 anchors × n_q comparable to iter 53/57.
"""
from __future__ import annotations

import logging
from typing import Any, Literal, Optional, Tuple

import numpy as np
import polars as pl

from ._anchor_alignment import align_anchors, anchors_to_raw
from ._squared_dists_shared import squared_dists as _squared_dists
from ._utils import require_seed, validate_numeric_input, softmax

logger = logging.getLogger(__name__)


def _regression_band_masks(y_t: np.ndarray, n_bands: int) -> list:
    """Quantile-band masks over ``y_t``; the first and last bands are open toward the tails."""
    quantiles = np.quantile(y_t, np.linspace(0.0, 1.0, n_bands + 1))
    masks = []
    for b in range(n_bands):
        if b == 0:
            masks.append(y_t <= quantiles[b + 1])
        elif b == n_bands - 1:
            masks.append(y_t > quantiles[b])
        else:
            masks.append((y_t > quantiles[b]) & (y_t <= quantiles[b + 1]))
    return masks


def _band_anchor_frame(
    feats: np.ndarray,
    anchors_per_band: int,
    effective_n_bands: int,
    task: str,
    column_prefix: str,
    dtype: type,
) -> dict[str, np.ndarray]:
    """Split the flat feature matrix into named columns (per-anchor weights, entropy, flat/band aggregates, argmaxes)."""
    n_anchors_total = effective_n_bands * anchors_per_band
    cols: dict[str, np.ndarray] = {}
    # weights[a]
    for a in range(n_anchors_total):
        b = a // anchors_per_band
        band_tag = f"Q{b+1}" if task == "regression" else ("pos" if b == 0 else "neg")
        sub = a % anchors_per_band
        cols[f"{column_prefix}_w_{band_tag}_a{sub}"] = feats[:, a].astype(dtype, copy=False)
    col_idx = n_anchors_total
    cols[f"{column_prefix}_entropy"] = feats[:, col_idx].astype(dtype, copy=False); col_idx += 1
    cols[f"{column_prefix}_flat_y_mean"] = feats[:, col_idx].astype(dtype, copy=False); col_idx += 1
    cols[f"{column_prefix}_flat_y_std"] = feats[:, col_idx].astype(dtype, copy=False); col_idx += 1
    for b in range(effective_n_bands):
        band_tag = f"Q{b+1}" if task == "regression" else ("pos" if b == 0 else "neg")
        cols[f"{column_prefix}_mass_{band_tag}"] = feats[:, col_idx].astype(dtype, copy=False); col_idx += 1
    cols[f"{column_prefix}_argmax_anchor"] = feats[:, col_idx].astype(dtype, copy=False); col_idx += 1
    cols[f"{column_prefix}_argmax_band"] = feats[:, col_idx].astype(dtype, copy=False); col_idx += 1
    return cols


def _fit_band_anchors(
    Xt_s: np.ndarray, y_t: np.ndarray, masks: list, n_bands: int, anchors_per_band: int, fold_seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit ``anchors_per_band`` K-means anchors per band and record each band's target mean, std and emptiness."""
    from sklearn.cluster import KMeans

    d = Xt_s.shape[1]
    n_anchors_total = n_bands * anchors_per_band
    all_anchors = np.zeros((n_anchors_total, d), dtype=np.float32)
    anchor_parent_band = np.zeros(n_anchors_total, dtype=np.int32)
    band_y_mean = np.zeros(n_bands, dtype=np.float32)
    band_y_std = np.zeros(n_bands, dtype=np.float32)
    band_empty = np.zeros(n_bands, dtype=bool)
    for b, mask in enumerate(masks):
        X_band = Xt_s[mask]
        y_band = y_t[mask]
        if X_band.shape[0] < 1:
            band_empty[b] = True
            # Still label these anchor slots with their TRUE parent band (not the np.zeros default of
            # 0), so band_masses/argmax_band aren't mislabeled into band 0 -- the anchors themselves
            # are masked out of the softmax below, so their zero band_y_mean/band_y_std never leak
            # into flat_y_mean/flat_y_std either.
            for a_local in range(anchors_per_band):
                anchor_parent_band[b * anchors_per_band + a_local] = b
            continue
        band_y_mean[b] = float(y_band.mean())
        band_y_std[b] = float(y_band.std()) + 1e-9
        # Need at least anchors_per_band points; otherwise pad with centroid replicas.
        n_clusters_eff = min(anchors_per_band, max(1, X_band.shape[0]))
        if n_clusters_eff == 1 or X_band.shape[0] < anchors_per_band:
            centroid = X_band.mean(axis=0) if X_band.shape[0] >= 1 else np.zeros(d, dtype=np.float32)
            for a_local in range(anchors_per_band):
                idx = b * anchors_per_band + a_local
                all_anchors[idx] = centroid
                anchor_parent_band[idx] = b
        else:
            km = KMeans(
                n_clusters=anchors_per_band,
                n_init=4,
                max_iter=50,
                random_state=int(fold_seed) + b * 17,
            )
            km.fit(X_band)
            for a_local in range(anchors_per_band):
                idx = b * anchors_per_band + a_local
                all_anchors[idx] = km.cluster_centers_[a_local].astype(np.float32)
                anchor_parent_band[idx] = b
    return all_anchors, anchor_parent_band, band_y_mean, band_y_std, band_empty


def _align_band_blocks(all_anchors: np.ndarray, reference_raw: np.ndarray, scaler: Optional[Any], anchors_per_band: int) -> np.ndarray:
    """Reorder each band's block of anchors to match the same block of the full-train reference anchors (raw space)."""
    aligned = all_anchors.copy()
    for start in range(0, all_anchors.shape[0], anchors_per_band):
        block = slice(start, start + anchors_per_band)
        aligned[block] = align_anchors(all_anchors[block], reference_raw[block], scaler)
    return np.asarray(aligned)


def compute_band_conditional_anchor_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: Optional[np.ndarray],
    splitter: Optional[Any] = None,
    *,
    seed: int,
    task: Literal["binary", "regression"] = "regression",
    n_bands: int = 5,
    anchors_per_band: int = 4,
    temp: float = 1.0,
    standardize: bool = True,
    column_prefix: str = "bcanc",
    dtype: type = np.float32,
) -> pl.DataFrame:
    """Band-conditional anchor attention features.

    Output: n_bands*anchors_per_band attention weights + entropy + flat_y_mean + flat_y_std +
    n_bands band-masses + argmax_anchor + argmax_band = n_anchors + n_bands + 5 features.
    """
    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)

    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    effective_n_bands = 2 if task == "binary" else n_bands

    def _process(Xt: np.ndarray, Xq: np.ndarray, y_t: np.ndarray, fold_seed: int, reference_raw: Optional[np.ndarray] = None) -> tuple:
        """Fit per-band K-means anchors on one train fold and score one query batch; returns (features, anchors in raw space).

        With ``reference_raw`` each band's anchors are Hungarian-matched to it so weight column ``a`` is the same cluster in every fold.
        """
        scaler = None
        if standardize:
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler().fit(Xt)
            Xt_s = scaler.transform(Xt).astype(np.float32)
            Xq_s = scaler.transform(Xq).astype(np.float32)
        else:
            Xt_s = Xt
            Xq_s = Xq
        if task == "binary":
            masks = [y_t > 0.5, y_t <= 0.5]
        else:
            masks = _regression_band_masks(y_t, effective_n_bands)

        all_anchors, anchor_parent_band, band_y_mean, band_y_std, band_empty = _fit_band_anchors(
            Xt_s, y_t, masks, effective_n_bands, anchors_per_band, fold_seed
        )
        if reference_raw is not None:
            all_anchors = _align_band_blocks(all_anchors, reference_raw, scaler, anchors_per_band)

        # Per-query softmax over all anchors.
        sq = _squared_dists(Xq_s, all_anchors)  # (n_q, n_total)
        scores = -sq
        if band_empty.any():
            scores = scores.copy()
            scores[:, band_empty[anchor_parent_band]] = -np.inf
        weights = softmax(scores, temp=temp)  # (n_q, n_anchors_total)
        entropy = -np.sum(weights * np.log(weights + 1e-9), axis=-1).astype(np.float32)

        anchor_y_mean = band_y_mean[anchor_parent_band]  # (n_anchors_total,)
        anchor_y_std = band_y_std[anchor_parent_band]
        flat_y_mean = (weights * anchor_y_mean[None, :]).sum(axis=-1).astype(np.float32)
        flat_y_std = (weights * anchor_y_std[None, :]).sum(axis=-1).astype(np.float32)

        # Per-band masses.
        n_q = Xq_s.shape[0]
        band_masses = np.zeros((n_q, effective_n_bands), dtype=np.float32)
        for b in range(effective_n_bands):
            band_idx_mask = anchor_parent_band == b
            band_masses[:, b] = weights[:, band_idx_mask].sum(axis=-1).astype(np.float32)

        argmax_anchor = weights.argmax(axis=-1).astype(np.float32)
        argmax_band = band_masses.argmax(axis=-1).astype(np.float32)

        # Concat: weights | entropy | flat_y_mean | flat_y_std | band_masses | argmax_anchor | argmax_band
        feats = np.column_stack([weights, entropy, flat_y_mean, flat_y_std, band_masses, argmax_anchor, argmax_band])
        return feats, anchors_to_raw(all_anchors, scaler)

    n_anchors_total = effective_n_bands * anchors_per_band
    n_features = n_anchors_total + 1 + 1 + 1 + effective_n_bands + 1 + 1  # weights + 4 scalars + band-masses + 2 argmax

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        feats, _ = _process(X_train_f, Xq, y_train_f, seed)
        return pl.DataFrame(_band_anchor_frame(feats, anchors_per_band, effective_n_bands, task, column_prefix, dtype))

    if splitter is None:
        raise ValueError("Mode A (X_query=None) requires a splitter.")
    n_train = X_train_f.shape[0]
    # NaN until a fold fills the row: a row no validation fold covers must not read as a real 0.0.
    out: np.ndarray = np.full((n_train, n_features), np.nan, dtype=dtype)
    splits = list(splitter.split(X_train_f))
    # Reference anchors = the full-train fit Mode B uses; each fold's anchors are matched to them.
    _, reference_raw = _process(X_train_f, X_train_f[:1], y_train_f, seed)
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        feats, _ = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx], int(seed) + fold_idx * 100, reference_raw)
        out[val_idx] = feats.astype(dtype, copy=False)
        logger.info("band_conditional_anchor: fold %d/%d done", fold_idx + 1, len(splits))

    return pl.DataFrame(_band_anchor_frame(out, anchors_per_band, effective_n_bands, task, column_prefix, dtype))
