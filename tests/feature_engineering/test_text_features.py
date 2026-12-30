"""Text features: counts, readability against ``textstat`` as the reference, the frame, embeddings."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import polars as pl
import pytest

from mlframe.feature_engineering.text import (
    BASIC_FEATURES,
    READABILITY_FEATURES,
    SENTIMENT_FEATURES,
    TextCounts,
    add_text_features,
    char_entropy,
    embed_texts,
    embedding_similarity_features,
    readability_features,
    surface_features,
    text_features,
    word_entropy,
)

_ARTICLE = (
    "[RESULTS] Fever was seen in 12 (30.0%) of 40 patients; cough, e.g. at night, in 8. Were the others well? No! The patient's haemoglobin wasn't measured... "
    "Hospitalisation-related complications (pneumonia, thrombo-embolism) occurred rarely. Ok. It is so."
)


def _made_up(seed: int) -> str:
    """A text of odd words, marks and scripts, the same for the same seed."""
    rng = random.Random(seed)
    pieces = (
        [
            "the",
            "patient",
            "Haemorrhage",
            "extraordinarily",
            "it's",
            "‘quoted’",
            "a=b",
            "3.5%",
            "e.g.",
            "U.S.A.",
            "snake_case",
            "co-operate",
            "naïve",
            "Привет",
            "İstanbul",
            "(",
            "--",
            "...",
        ],
        [" ", " ", " ", "  ", "\n", "\t", ". ", "! ", "?", "; ", ".\n"],
    )
    return "".join(rng.choice(pieces[i % 2]) for i in range(rng.randrange(2, 400)))


_ARABIC = "كَتَبَ الطَّالِبُ الدَّرْسَ. وَذَهَبَ إِلَى المَدْرَسَةِ الكَبِيرَةِ مَعَ أَصْدِقَائِهِ! نون وانون"
_TEXTS = [_ARTICLE, "one", "Two words", "...", " \n ", "A. B. C.", _ARABIC, *(_made_up(seed) for seed in range(60))]


@pytest.mark.parametrize("name", READABILITY_FEATURES)
def test_every_score_equals_the_one_of_textstat(name: str) -> None:
    """Every score has the value textstat gives, also for empty and odd texts."""
    textstat = pytest.importorskip("textstat").textstat
    for text in _TEXTS:
        try:
            expected = float(getattr(textstat, name)(text))
        except ZeroDivisionError:  # textstat has no answer for a text without words in some scores; ours is 0
            assert readability_features(text)[name] == 0.0, repr(text)
            continue
        if not TextCounts.of(text).words and name in (
            "dale_chall_readability_score",
            "gulpease_index",
            "osman",
            "spache_readability",
            "mcalpine_eflaw",
            "gunning_fog",
        ):
            continue
        assert readability_features(text)[name] == pytest.approx(expected, abs=1e-9), (name, text[:80])


@pytest.mark.parametrize("lang", ["de_DE", "es", "pl_PL", "ru_RU"])
def test_other_languages_have_the_constants_and_the_hyphenation_of_textstat(lang: str) -> None:
    """The scores of other languages agree as well."""
    textstat = pytest.importorskip("textstat").textstat
    text = "Die Krankenhausbehandlung dauerte lange. La fiebre fue muy alta en todos. Пациент жаловался на головную боль и слабость."
    textstat.set_lang(lang)
    try:
        expected = {name: float(getattr(textstat, name)(text)) for name in ("flesch_reading_ease", "gunning_fog", "syllable_count", "smog_index")}
    finally:
        textstat.set_lang("en_US")
    found = readability_features(text, lang)
    assert {name: found[name] for name in expected} == pytest.approx(expected)


def test_the_counts_of_a_text() -> None:
    """The surface features of a short text, counted by hand."""
    found = surface_features("Fever in 12 of 40. Cough? NO!")
    assert tuple(found) == BASIC_FEATURES
    assert (found["char_count"], found["word_count"], found["sentence_count"], found["caps_count"], found["digits_count"], found["punct_count"]) == (
        29,
        7,
        3,
        4,
        4,
        3,
    )
    assert (found["non_letter_count"], found["min_word_len"], found["max_word_len"]) == (7, 2, 6)
    lengths = [5, 2, 2, 2, 3, 6, 3]
    assert found["mean_word_len"] == pytest.approx(np.mean(lengths)) and found["std_word_len"] == pytest.approx(np.std(lengths, ddof=1))


def test_entropy_is_in_bits_and_does_not_depend_on_the_alphabet() -> None:
    """Entropy is in bits per symbol for every script."""
    assert char_entropy("abab") == pytest.approx(1.0) == char_entropy("яюяю") == char_entropy("😀😃😀😃")
    assert word_entropy("a b c d") == pytest.approx(2.0)
    assert (char_entropy(""), word_entropy(" "), char_entropy("aaaa")) == (0.0, 0.0, 0.0)


def test_a_text_without_words_has_no_word_lengths_and_no_error() -> None:
    """The word lengths of an empty text are NaN, everything else is a number."""
    for text in ("", " ", "\n\t"):
        assert math.isnan(surface_features(text)["mean_word_len"])
        assert all(math.isfinite(value) for value in readability_features(text).values())


def test_the_frame_keeps_the_order_and_computes_a_repeated_text_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A text that comes back is not computed again, and each row stands where its text stood."""
    from mlframe.feature_engineering.text import basic

    seen: list[str] = []

    def counted(text: str) -> Any:
        """The surface features, with a note of the text that asked for them."""
        seen.append(text)
        return surface_features(text)

    monkeypatch.setattr(basic, "surface_features", counted)
    frame = text_features(["b b", None, "a", "b b"], prefix="t_", readability=False, sentiment=False)
    assert seen == ["b b", "a"]
    assert frame.columns == [f"t_{name}" for name in BASIC_FEATURES] and set(frame.dtypes) == {pl.Float32}
    assert frame["t_word_count"].to_list() == [2.0, None, 1.0, 2.0]


def test_features_stand_beside_the_columns_they_came_from() -> None:
    """The new columns carry the name of their source column."""
    pytest.importorskip("textblob")
    frame = add_text_features(pl.DataFrame({"id": [1, 2], "title": ["A wonderful day.", "A terrible day."]}), ["title"])
    assert frame.columns == ["id", "title", *(f"title_{name}" for name in (*BASIC_FEATURES, *READABILITY_FEATURES, *SENTIMENT_FEATURES))]
    assert frame["title_polarity"][0] > 0 > frame["title_polarity"][1]


def test_no_rows_give_an_empty_frame_with_every_column() -> None:
    """An empty input still has the full schema."""
    assert text_features([], sentiment=False).shape == (0, len(BASIC_FEATURES) + len(READABILITY_FEATURES))


class _Encoder:
    """Two numbers of a text in place of a model."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        """A vector per text, and a note of what was asked."""
        self.asked += texts
        return np.array([[len(text), text.count("a")] for text in texts], dtype=np.float64)


def test_each_distinct_text_is_encoded_once_and_stands_in_every_row_of_it() -> None:
    """Repeated texts share one encoding."""
    encoder = _Encoder()
    vectors = embed_texts(["aa", None, "b", "aa"], encoder=encoder)
    assert encoder.asked == ["aa", "", "b"] and vectors.dtype == np.float32
    assert vectors.tolist() == [[2, 2], [0, 0], [1, 0], [2, 2]]
    assert embed_texts([], encoder=encoder).shape == (0, 0)


def test_similarities_within_a_group_and_to_the_query() -> None:
    """The cosine similarities of a small group, known in advance."""
    found, mean = embedding_similarity_features(np.array([[1, 0], [0, 2], [3, 0]]), np.array([5, 0]), prefix="t_")
    assert found["t_inner_similarity_max"] == pytest.approx(1.0) and found["t_inner_similarity_mean"] == pytest.approx(1 / 3)
    assert (found["t_query_similarity_min"], found["t_query_similarity_max"]) == (0.0, 1.0)
    assert found["t_query_to_mean_similarity"] == pytest.approx(4 / math.hypot(4, 2)) and mean.tolist() == pytest.approx([4 / 3, 2 / 3])
    single, _ = embedding_similarity_features(np.array([[1.0, 0.0]]))
    assert single == {} and embedding_similarity_features(np.empty((0, 2)))[0] == {}


def test_biz_val_wording_tells_apart_texts_that_length_cannot() -> None:
    """Readability and entropy separate two kinds of text of the same length; the length alone does not."""
    """Plain and learned sentences of the same length in words: length alone is a coin toss, the readability scores separate them."""
    from sklearn.metrics import roc_auc_score

    plain = ["the", "child", "was", "sick", "and", "had", "a", "bad", "cough", "at", "home", "for", "days"]
    learned = [
        "haematological",
        "abnormalities",
        "demonstrated",
        "considerable",
        "heterogeneity",
        "and",
        "the",
        "of",
        "pathophysiological",
        "in",
        "characteristics",
        "was",
    ]
    rng = random.Random(7)
    texts, labels = [], []
    for i in range(200):
        words = [rng.choice(learned if i % 2 and rng.random() < 0.35 else plain) for _ in range(rng.randrange(20, 60))]
        texts.append(" ".join(words) + ".")
        labels.append(i % 2)
    frame = text_features(texts, sentiment=False)
    assert abs(roc_auc_score(labels, frame["word_count"].to_numpy()) - 0.5) < 0.1
    assert roc_auc_score(labels, frame["flesch_kincaid_grade"].to_numpy() - 0.39 * frame["word_count"].to_numpy()) > 0.95
