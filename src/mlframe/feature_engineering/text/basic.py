"""Counts, word lengths, entropies and sentiment of a text, and the frame that puts every text feature of a column side by side."""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Optional

import numpy as np

from .readability import READABILITY_FEATURES, readability_features

if TYPE_CHECKING:
    import polars as pl

BASIC_FEATURES: tuple[str, ...] = (
    "char_count",
    "nunique_chars",
    "word_count",
    "sentence_count",
    "caps_count",
    "digits_count",
    "non_letter_count",
    "punct_count",
    "nunique_words",
    "min_word_len",
    "max_word_len",
    "mean_word_len",
    "std_word_len",
    "char_entropy",
    "word_entropy",
)
SENTIMENT_FEATURES: tuple[str, ...] = ("polarity", "subjectivity")

_SENTENCE_END = re.compile(r"[.!?]+")
_ASCII_PUNCTUATION = np.array([ord(c) for c in string.punctuation])


def _entropy(counts: np.ndarray) -> float:
    """Bits per symbol."""
    if counts.size == 0:
        return 0.0
    share = counts / counts.sum()
    return float(max(0.0, -(share * np.log2(share)).sum()))


def _characters(text: str) -> tuple[np.ndarray, np.ndarray]:
    """The distinct code points of ``text`` and how often each stands in it."""
    codes = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)
    if codes.size and codes.max() < 65536:  # a table is several times faster than a sort, and small without emoji
        table = np.bincount(codes)
        present = np.flatnonzero(table)
        return present, table[present]
    return np.unique(codes, return_counts=True)


def char_entropy(text: str) -> float:
    """Shannon entropy of the characters, bits per character; 0 for an empty text."""
    return _entropy(_characters(text)[1])


def word_entropy(text: str) -> float:
    """Shannon entropy of the words as they are written, bits per word; 0 for a text without words."""
    return _entropy(np.fromiter(Counter(text.split()).values(), dtype=np.int64))


def surface_features(text: str) -> dict[str, float]:
    """The features of ``BASIC_FEATURES``. The word lengths of a text without words are NaN. ``non_letter_count`` counts everything but A-Z, a-z and the space."""
    points, counts = _characters(text)

    def between(first: str, last: str) -> int:
        """How many characters lie between two others, both included."""
        return int(counts[(points >= ord(first)) & (points <= ord(last))].sum())

    words = Counter(text.split())
    lengths = np.fromiter(map(len, words), dtype=np.float64, count=len(words))
    times = np.fromiter(words.values(), dtype=np.float64, count=len(words))
    n = times.sum()
    mean = float((lengths * times).sum() / n) if n else float("nan")
    capitals, chars = between("A", "Z"), len(text)
    return {
        "char_count": float(chars),
        "nunique_chars": float(points.size),
        "word_count": float(n),
        "sentence_count": float(len(_SENTENCE_END.findall(text))),
        "caps_count": float(capitals),
        "digits_count": float(between("0", "9")),
        "non_letter_count": float(chars - capitals - between("a", "z") - between(" ", " ")),
        "punct_count": float(counts[np.isin(points, _ASCII_PUNCTUATION)].sum()),
        "nunique_words": float(len(words)),
        "min_word_len": float(lengths.min()) if n else float("nan"),
        "max_word_len": float(lengths.max()) if n else float("nan"),
        "mean_word_len": mean,
        "std_word_len": float(np.sqrt((times * (lengths - mean) ** 2).sum() / (n - 1))) if n > 1 else float("nan"),
        "char_entropy": _entropy(counts),
        "word_entropy": _entropy(times),
    }


def sentiment_features(text: str) -> dict[str, float]:
    """Polarity (-1 to 1) and subjectivity (0 to 1) by the English lexicon of ``textblob``."""
    from textblob import TextBlob

    polarity, subjectivity = TextBlob(text).sentiment
    return {"polarity": float(polarity), "subjectivity": float(subjectivity)}


def text_features(texts: Iterable[Optional[str]], prefix: str = "", *, readability: bool = True, sentiment: bool = True, lang: str = "en_US") -> "pl.DataFrame":
    """One row per text, float32. A missing text (None) gives a row of nulls, an empty one is counted.

    A text that occurs more than once is computed once. ``readability`` needs ``textstat``, ``pyphen`` and ``cmudict``; ``sentiment`` needs ``textblob`` and knows English
    only; it is by far the slowest part on long texts.
    """
    import polars as pl

    names = [*BASIC_FEATURES, *(READABILITY_FEATURES if readability else ()), *(SENTIMENT_FEATURES if sentiment else ())]
    rows: dict[str, tuple[float, ...]] = {}
    asked: Sequence[Optional[str]] = list(texts)
    for text in asked:
        if text is None or text in rows:
            continue
        found = surface_features(text)
        if readability:
            found.update(readability_features(text, lang))
        if sentiment:
            found.update(sentiment_features(text))
        rows[text] = tuple(found[name] for name in names)
    missing = (None,) * len(names)
    return pl.DataFrame([missing if text is None else rows[text] for text in asked], schema={f"{prefix}{name}": pl.Float32 for name in names}, orient="row")


def add_text_features(
    frame: "pl.DataFrame", columns: Iterable[str], prefix: str = "", *, readability: bool = True, sentiment: bool = True, lang: str = "en_US"
) -> "pl.DataFrame":
    """``frame`` with the text features of each of ``columns`` beside it, named ``{prefix}{column}_{feature}``."""
    import polars as pl

    blocks = [
        text_features(frame[column].cast(pl.String).to_list(), f"{prefix}{column}_", readability=readability, sentiment=sentiment, lang=lang)
        for column in columns
    ]
    return pl.concat([frame, *blocks], how="horizontal")
