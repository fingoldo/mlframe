"""Features of free text: one row of numbers per document, for a tabular model.

Submodules:
    basic       - ``text_features`` (a frame with every feature below), character and word counts, word lengths, entropies, sentiment.
    readability - ``TextCounts`` (one pass over a text) and 17 readability scores computed from it, equal to those of ``textstat``.
    embeddings  - sentence embeddings, and how close the items of a group are to each other and to a query.

``textblob`` (sentiment), ``textstat`` with ``pyphen`` and ``cmudict`` (readability) and ``sentence-transformers`` (embeddings) are optional: extra ``text``.
"""

from __future__ import annotations

from .basic import BASIC_FEATURES, SENTIMENT_FEATURES, add_text_features, char_entropy, sentiment_features, surface_features, text_features, word_entropy
from .embeddings import embed_texts, embedding_similarity_features
from .readability import READABILITY_FEATURES, TextCounts, readability_features

__all__ = [
    "BASIC_FEATURES",
    "READABILITY_FEATURES",
    "SENTIMENT_FEATURES",
    "TextCounts",
    "add_text_features",
    "char_entropy",
    "embed_texts",
    "embedding_similarity_features",
    "readability_features",
    "sentiment_features",
    "surface_features",
    "text_features",
    "word_entropy",
]
