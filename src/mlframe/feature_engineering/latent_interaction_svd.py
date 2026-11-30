"""SVD latent-factor embeddings of an (entity x item) interaction matrix, optionally TF-IDF/time weighted.

Distinct from the pre-existing ``cat_cooccurrence_svd`` (a per-ROW categorical-pair encoder producing a
single-column embedding for a `src_col` category from its contingency with `other_col`): this builds a full
sparse ENTITY x ITEM interaction matrix from an events log (one row per interaction, e.g. customer x item
purchase), optionally TF-IDF-reweighted and/or time-decayed, and returns BOTH row (entity) and column (item)
latent embeddings via truncated SVD -- the pattern used for customer-item, customer-brand, customer-coupon
relational features in a 5th-place AmExpert-2019 solution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfTransformer


def _positions_in(vocab: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Position of each of ``values`` in ``vocab`` (``-1`` when absent), as the dict lookup it replaces gave.

    A strictly increasing vocabulary (what ``np.unique`` returns) is searched with ``np.searchsorted``; anything else, or values the vocabulary cannot be
    compared with, takes the original dictionary path. The Python loop over every event row was most of this function's time (24-F37).
    """
    vocab = np.asarray(vocab)
    try:
        if vocab.size and bool(np.all(vocab[1:] > vocab[:-1])):
            pos = np.searchsorted(vocab, values)
            clipped = np.minimum(pos, vocab.size - 1)
            return np.where(vocab[clipped] == values, clipped, -1).astype(np.int64)
    except TypeError:
        pass
    index = {v: i for i, v in enumerate(vocab)}
    return np.array([index.get(v, -1) for v in values], dtype=np.int64)


def _event_weights(
    events_df: pd.DataFrame,
    weight_col: Optional[str],
    time_col: Optional[str],
    time_decay_half_life: Optional[float],
    reference_time: Optional[float],
) -> Tuple[np.ndarray, Optional[float]]:
    """Per-event weights (count or ``weight_col``) with the optional time decay applied, and the decay anchor actually used (``None`` without decay)."""
    weights = events_df[weight_col].to_numpy(dtype=np.float64) if weight_col is not None else np.ones(len(events_df), dtype=np.float64)
    if time_col is None or time_decay_half_life is None:
        return weights, None
    t = events_df[time_col].to_numpy(dtype=np.float64)
    ref = float(reference_time) if reference_time is not None else float(t.max())
    return weights * 0.5 ** ((ref - t) / time_decay_half_life), ref


def _weighted_matrix(
    events_df: pd.DataFrame,
    row_entity: str,
    col_entity: str,
    weight_col: Optional[str],
    time_col: Optional[str],
    time_decay_half_life: Optional[float],
    reference_time: Optional[float],
    row_uniq: np.ndarray,
    col_uniq: Optional[np.ndarray],
) -> Tuple["sparse.csr_matrix", np.ndarray, np.ndarray, np.ndarray]:
    """Build the (row x col) weighted count matrix, reusing ``col_uniq`` as-is when given (frozen-basis path).

    Returns ``(matrix, row_uniq, col_uniq, row_oov_mass_fraction)`` -- the last is, per row entity, the
    fraction of its RAW (pre-TF-IDF) interaction weight mass that landed on column entities absent from
    ``col_uniq`` (always 0 when ``col_uniq`` is None, i.e. the normal fit path with no frozen vocabulary).
    """
    weights, _ = _event_weights(events_df, weight_col, time_col, time_decay_half_life, reference_time)

    row_vals = events_df[row_entity].to_numpy()
    col_vals = events_df[col_entity].to_numpy()

    if col_uniq is None:
        col_uniq_out, col_inv = np.unique(col_vals, return_inverse=True)
        in_vocab = np.ones(len(events_df), dtype=bool)
    else:
        col_uniq_out = col_uniq
        col_inv = _positions_in(col_uniq_out, col_vals)
        in_vocab = col_inv >= 0

    row_inv = _positions_in(row_uniq, row_vals)
    if (row_inv < 0).any():
        raise KeyError(row_vals[int(np.argmax(row_inv < 0))])

    n_rows, n_cols = len(row_uniq), len(col_uniq_out)
    total_mass = np.zeros(n_rows, dtype=np.float64)
    np.add.at(total_mass, row_inv, weights)
    oov_mass = np.zeros(n_rows, dtype=np.float64)
    if not in_vocab.all():
        np.add.at(oov_mass, row_inv[~in_vocab], weights[~in_vocab])
    with np.errstate(divide="ignore", invalid="ignore"):
        row_oov_fraction = np.divide(oov_mass, total_mass, out=np.zeros(n_rows, dtype=np.float64), where=total_mass > 0)
    row_oov_fraction[total_mass == 0] = 1.0

    M = sparse.coo_matrix((weights[in_vocab], (row_inv[in_vocab], col_inv[in_vocab])), shape=(n_rows, n_cols)).tocsr()
    return M, row_uniq, col_uniq_out, row_oov_fraction


@dataclass
class FittedLatentInteractionSvd:
    """Fitted TF-IDF (optional) + SVD basis over a frozen item vocabulary, reusable for NEW row entities.

    Refitting per inference batch would let the item vocabulary/SVD axes drift from the training corpus;
    ``transform_new_entities`` instead applies the already-fitted ``tfidf``/``svd`` transformers on the SAME
    ``col_uniq`` item vocabulary, and reports each new entity's out-of-vocabulary interaction-weight mass
    (interactions with items never seen during fit, which are silently dropped from the frozen vocabulary) as
    a reliability diagnostic -- mirrors ``tfidf_svd_entity_embedding.FittedTfidfSvdEntityEmbedding``.
    """

    col_uniq: np.ndarray
    tfidf: Optional["TfidfTransformer"]
    svd: "TruncatedSVD"
    row_entity: str
    col_entity: str
    reference_time: Optional[float] = None  # the fit-time decay anchor, reused as transform's default so batches share one time origin

    def transform_new_entities(
        self,
        events_df: pd.DataFrame,
        weight_col: Optional[str] = None,
        time_col: Optional[str] = None,
        time_decay_half_life: Optional[float] = None,
        reference_time: Optional[float] = None,
    ) -> pd.DataFrame:
        """Embed row entities in ``events_df`` on the already-fitted item vocabulary/SVD basis (no refitting).

        Returns one row per unique row entity, columns ``svd_0..svd_{n-1}`` plus ``oov_weight_fraction`` --
        the fraction of that entity's raw interaction weight mass spent on items absent from the fitted item
        vocabulary (0 = every interaction was with a known item, 1 = every interaction is with a novel item
        and the row is embedded as an all-zero vector, i.e. a cold-start fallback at the SVD origin).
        """
        if self.row_entity not in events_df.columns or self.col_entity not in events_df.columns:
            raise ValueError(f"transform_new_entities: {self.row_entity!r}/{self.col_entity!r} must both be columns of events_df")
        # An empty events_df (a predict batch whose entities have zero interaction history yet) has
        # no row entities to look up at all -- TfidfTransformer.transform rejects a 0-sample matrix,
        # so short-circuit here with an empty (but correctly-shaped/typed) result rather than crash.
        # Callers joining this onto a fixed entity list (e.g. via a lookup dict) already treat a
        # missing key as cold-start (all-zero embedding); this just makes that path reachable when
        # EVERY row entity in the batch is missing, not only some of them.
        if len(events_df) == 0:
            col_names = [f"svd_{i}" for i in range(self.svd.n_components)]
            empty = pd.DataFrame(columns=[*col_names, "oov_weight_fraction"])
            empty.index.name = self.row_entity
            return empty
        # Without an explicit anchor the decay would be anchored at THIS batch's latest event, shifting every weight relative to the fitted
        # basis (audit 05-F17); default to the anchor the basis was fitted with.
        if reference_time is None:
            reference_time = self.reference_time
        row_uniq = np.unique(events_df[self.row_entity].to_numpy())
        M, row_uniq, _, row_oov_fraction = _weighted_matrix(
            events_df,
            self.row_entity,
            self.col_entity,
            weight_col,
            time_col,
            time_decay_half_life,
            reference_time,
            row_uniq,
            self.col_uniq,
        )
        if self.tfidf is not None:
            M = self.tfidf.transform(M)
        row_emb = self.svd.transform(M)
        col_names = [f"svd_{i}" for i in range(row_emb.shape[1])]
        row_df = pd.DataFrame(row_emb, index=row_uniq, columns=col_names)
        row_df.index.name = self.row_entity
        row_df["oov_weight_fraction"] = row_oov_fraction
        return row_df


def latent_interaction_features(
    events_df: pd.DataFrame,
    row_entity: str,
    col_entity: str,
    weight_col: Optional[str] = None,
    time_col: Optional[str] = None,
    time_decay_half_life: Optional[float] = None,
    reference_time: Optional[float] = None,
    use_tfidf: bool = True,
    n_components: int = 10,
    random_state: int = 0,
    return_fitted: bool = False,
) -> Union[Tuple[pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.DataFrame, FittedLatentInteractionSvd]]:
    """Build a sparse (row_entity x col_entity) interaction matrix and return SVD row/column embeddings.

    Parameters
    ----------
    events_df
        One row per interaction event (e.g. a purchase, a click).
    row_entity, col_entity
        Columns defining the two axes of the interaction matrix (e.g. ``"customer_id"``, ``"item_id"``).
    weight_col
        Optional numeric column to sum per ``(row_entity, col_entity)`` cell instead of a plain interaction
        count (e.g. purchase amount).
    time_col, time_decay_half_life, reference_time
        When all three are given, each event's weight (count or ``weight_col``) is multiplied by
        ``0.5 ** ((reference_time - time_col) / time_decay_half_life)`` before aggregation -- more recent
        events contribute more. ``reference_time`` defaults to ``events_df[time_col].max()``; that fit-time anchor is stored on the
        fitted object and reused by ``transform_new_entities`` unless it is given its own ``reference_time``.
    use_tfidf
        Apply TF-IDF reweighting (via ``sklearn.feature_extraction.text.TfidfTransformer``, treating each
        row-entity's interaction-count vector as a "document" over item "terms") to the (possibly time-
        decayed) count matrix before SVD -- downweights ubiquitous items, upweights entity-distinctive ones.
    n_components
        Number of SVD components (capped at the matrix's rank).
    random_state
        Passed to ``TruncatedSVD``.
    return_fitted
        When ``True``, also return a :class:`FittedLatentInteractionSvd` capturing the fitted item vocabulary,
        TF-IDF transformer (if used) and SVD basis, so NEW row entities (e.g. cold-start customers seen only
        at inference) can be embedded later via ``transform_new_entities`` on the SAME frozen basis, with an
        OOV interaction-weight-fraction reliability diagnostic, instead of leaking/refitting on the new batch.
        Default ``False`` preserves the prior return type and is bit-identical to the pre-extension behavior.

    Returns
    -------
    tuple
        ``(row_embeddings, col_embeddings)`` -- DataFrames indexed by the entity id, columns
        ``svd_0..svd_{n-1}``. If ``return_fitted=True``, a
        ``(row_embeddings, col_embeddings, FittedLatentInteractionSvd)`` triple instead.
    """
    if row_entity not in events_df.columns or col_entity not in events_df.columns:
        raise ValueError(f"latent_interaction_features: {row_entity!r}/{col_entity!r} must both be columns of events_df")

    weights, fit_reference_time = _event_weights(events_df, weight_col, time_col, time_decay_half_life, reference_time)

    row_uniq, row_inv = np.unique(events_df[row_entity].to_numpy(), return_inverse=True)
    col_uniq, col_inv = np.unique(events_df[col_entity].to_numpy(), return_inverse=True)
    n_rows, n_cols = len(row_uniq), len(col_uniq)

    if min(n_rows, n_cols) < 2:
        # TruncatedSVD needs >=2 features; n_eff = min(n_components, max(1, min(n_rows, n_cols) - 1)) floors
        # to 1 here, and sklearn's own internal error ("Found array with 1 feature(s) ... a minimum of 2 is
        # required") gives no indication this traces back to a degenerate (single-distinct-entity) input.
        raise ValueError(
            f"latent_interaction_features: need >=2 distinct entities on both {row_entity!r} and {col_entity!r} "
            f"for a meaningful SVD; got n_rows={n_rows}, n_cols={n_cols}."
        )

    M = sparse.coo_matrix((weights, (row_inv, col_inv)), shape=(n_rows, n_cols)).tocsr()

    tfidf = None
    if use_tfidf:
        from sklearn.feature_extraction.text import TfidfTransformer

        tfidf = TfidfTransformer()
        M = tfidf.fit_transform(M)

    from sklearn.decomposition import TruncatedSVD

    n_eff = min(n_components, max(1, min(n_rows, n_cols) - 1))
    svd = TruncatedSVD(n_components=n_eff, random_state=random_state)
    row_emb = svd.fit_transform(M)
    col_emb = svd.components_.T  # (n_cols, n_eff), the item-side embedding sharing the same latent axes

    col_names = [f"svd_{i}" for i in range(n_eff)]
    row_df = pd.DataFrame(row_emb, index=row_uniq, columns=col_names)
    col_df = pd.DataFrame(col_emb, index=col_uniq, columns=col_names)
    row_df.index.name = row_entity
    col_df.index.name = col_entity

    if not return_fitted:
        return row_df, col_df
    fitted = FittedLatentInteractionSvd(
        col_uniq=col_uniq, tfidf=tfidf, svd=svd, row_entity=row_entity, col_entity=col_entity, reference_time=fit_reference_time
    )
    return row_df, col_df, fitted


__all__ = ["latent_interaction_features", "FittedLatentInteractionSvd"]
