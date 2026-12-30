"""Sentence embeddings of texts, and the closeness of a group of texts to each other and to a query."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Optional

import numpy as np

DEFAULT_MODEL = "distiluse-base-multilingual-cased-v1"
_STATISTICS = ("min", "mean", "max", "std")


@lru_cache(maxsize=2)
def _encoder(model_name: str, device: Optional[str], cache_folder: Optional[str]) -> Any:
    """The model, loaded once per name and device."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device, cache_folder=cache_folder)


def embed_texts(
    texts: Sequence[Optional[str]],
    model_name: str = DEFAULT_MODEL,
    *,
    batch_size: int = 32,
    device: Optional[str] = None,
    cache_folder: Optional[str] = None,
    encoder: Any = None,
) -> np.ndarray:
    """One float32 row per text; a missing text is embedded as an empty one. Each distinct text is encoded once, all of them in batches.

    ``encoder`` is anything with ``encode(list of texts, batch_size=...)``; without it ``model_name`` is loaded through ``sentence-transformers`` on ``device`` (its own
    choice when None: the GPU when there is one). A model reads only the first tokens of a long text, so embed a long document by its parts.
    """
    asked = [text or "" for text in texts]
    distinct: dict[str, int] = {}
    for text in asked:
        distinct.setdefault(text, len(distinct))
    if not distinct:
        return np.empty((0, 0), dtype=np.float32)
    model = _encoder(model_name, device, cache_folder) if encoder is None else encoder
    encoded = np.asarray(model.encode(list(distinct), batch_size=batch_size), dtype=np.float32)
    return encoded[[distinct[text] for text in asked]]


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Rows of length 1; a row of zeros stays as it is."""
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    unit: np.ndarray = np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)
    return unit


def _described(values: np.ndarray, name: str) -> dict[str, float]:
    """The ``_STATISTICS`` of ``values`` as ``{name}_{statistic}``."""
    return {f"{name}_{statistic}": float(getattr(values, statistic)()) for statistic in _STATISTICS}


def embedding_similarity_features(items: np.ndarray, query: Optional[np.ndarray] = None, prefix: str = "") -> tuple[dict[str, float], np.ndarray]:
    """``(features, mean vector)`` of one group of embedded texts, one row per item.

    The features are the min, mean, max and standard deviation of the cosine similarity between every two items (absent for a single one) and, with ``query``, of the
    similarity of each item to it, and the similarity of the mean vector to the query. A group without items has no features.
    """
    items = np.asarray(items, dtype=np.float32)
    if len(items) == 0:
        return {}, np.empty(0, dtype=np.float32)
    out: dict[str, float] = {}
    unit = _unit(items)
    if len(items) > 1:
        out.update(_described((unit @ unit.T)[np.tril_indices(len(items), -1)], f"{prefix}inner_similarity"))
    mean = items.mean(axis=0)
    if query is not None:
        towards = _unit(np.asarray(query, dtype=np.float32).ravel())
        out.update(_described(unit @ towards, f"{prefix}query_similarity"))
        out[f"{prefix}query_to_mean_similarity"] = float(_unit(mean) @ towards)
    return out, mean
