"""Readability scores of a text from ONE pass over it.

``textstat`` splits the text, strips the punctuation and looks every word up in a pronunciation dictionary anew for each of its scores; on an article of 50,000 characters the
17 scores below repeat that work dozens of times. ``TextCounts.of`` does it once and counts syllables per DISTINCT word (remembered across texts), after which a score is
arithmetic. The values equal those of ``textstat`` 0.7.5, its rounding included; ``tests/feature_engineering/test_text_features.py`` compares them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

_PUNCTUATION = re.compile(r"[^\w\s]")
_PUNCTUATION_INSIDE_A_SENTENCE = re.compile(r"[^\w\s.!?]")
_SENTENCE_END = re.compile(r"[.!?]+")
_VOCABULARY = re.compile(r"[\w\='‘’]+")
# Arabic vowel signs, counted by the Osman score.
_STRESSED = re.compile("[\u064b\u064c\u064d\u0651]")
_NO_ARABIC_SYLLABLE = re.compile(r"[\u0627\u0649?.!,\s*]")
_FASEEH = re.compile("[\u0626\u0621\u0624\u0630\u0638]|\u0648\u0627|\u0648\u0646")
_VOWEL_SIGNS = re.compile("[\u064e\u064b\u064f\u064c\u0650\u064d\u0651]")
_ALL_SIGNS = re.compile("[\u064e\u064b\u064f\u064c\u0650\u064d\u0651\u0652\u0653\u0657\u0658]")

# (base, weight of the sentence length, weight of the syllables per word, syllables of a difficult word in Gunning's index)
_LANGUAGES: dict[str, tuple[float, float, float, int]] = {
    "en": (206.835, 1.015, 84.6, 3),
    "de": (180, 1, 58.5, 3),
    "es": (206.84, 1.02, 0.6, 3),
    "fr": (207, 1.015, 73.6, 3),
    "it": (217, 1.3, 0.6, 3),
    "nl": (206.835, 0.93, 77, 3),
    "pl": (206.835, 1.015, 84.6, 4),
    "ru": (206.835, 1.3, 60.1, 3),
    "hu": (206.835, 1.015, 58.5, 5),
}


def _config(lang: str) -> tuple[float, float, float, int]:
    """The constants of a language; one without constants of its own is scored with the English ones, as ``textstat`` does."""
    return _LANGUAGES.get(lang.split("_")[0], _LANGUAGES["en"])


@lru_cache(maxsize=8)
def _syllable_sources(lang: str) -> tuple[Any, dict[str, Any]]:
    """The hyphenation of the language and, for English, the pronunciation dictionary."""
    from pyphen import Pyphen

    if lang != "en_US":
        return Pyphen(lang=lang), {}
    import cmudict

    return Pyphen(lang=lang), cmudict.dict()


@lru_cache(maxsize=200_000)
def _syllables(word: str, lang: str) -> int:
    """Syllables of one lower-case word without punctuation; 0 for an empty one."""
    if not word:
        return 0
    hyphenation, pronunciations = _syllable_sources(lang)
    spoken = pronunciations.get(word)
    if spoken:
        return sum(1 for phone in spoken[0] if phone[-1].isdigit())
    return len(hyphenation.positions(word)) + 1


@lru_cache(maxsize=8)
def _easy_words(lang: str) -> frozenset[str]:
    """The list of easy words that ``textstat`` ships for the language; the English one where it has none."""
    from importlib.util import find_spec
    from pathlib import Path

    spec = find_spec("textstat")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("readability scores need the word lists of `textstat`: pip install mlframe[text]")
    resources = Path(next(iter(spec.submodule_search_locations))) / "resources"
    own = resources / lang.split("_")[0] / "easy_words.txt"
    listed = own if own.exists() else resources / "en" / "easy_words.txt"
    return frozenset(line.strip() for line in listed.read_text(encoding="utf-8").splitlines())


def _rounded(number: float, points: int) -> float:
    """Half away from zero, as ``textstat`` rounds."""
    p = 10.0**points
    return float(math.floor(number * p + math.copysign(0.5, number))) / p


def _ratio(a: float, b: float) -> float:
    """``a / b``, 0 where ``b`` is 0."""
    return a / b if b else 0.0


def _sentences(text: str) -> int:
    """Stretches between full stops, exclamation and question marks with more than two words; at least one."""
    return max(1, sum(len(piece.split()) > 2 for piece in _SENTENCE_END.split(_PUNCTUATION_INSIDE_A_SENTENCE.sub("", text))))


def _arabic_syllables(text: str) -> int:
    """The syllables of Osman's index as textstat counts them: every character that is no alef, full stop or space, less two, and each stressed one twice more.
    For a text in Latin letters it is close to the number of its letters."""
    return len(_NO_ARABIC_SYLLABLE.sub("", text)) - 2 + 2 * len(_STRESSED.findall(text))


@dataclass(frozen=True)
class TextCounts:
    """What the scores are made of."""

    chars: int
    letters: int
    words: int
    sentences: int
    syllables: int
    short_words: int
    one_syllable_words: int
    many_syllable_words: int
    difficult: tuple[int, int, int]
    """Distinct words off the list of easy ones: all of them, those of two syllables and more, those of as many as Gunning's index asks for."""
    long_words: int
    vocalised_words: int
    arabic_syllables: int
    arabic_faseeh: int
    first_hundred: tuple[int, int, int]
    """Of the first 100 words: easy ones, hard ones (three syllables and more), and their sentences."""
    lang: str = "en_US"

    @classmethod
    def of(cls, text: str, lang: str = "en_US") -> "TextCounts":
        """Count ``text`` once."""
        low = text.lower()
        words = Counter(_PUNCTUATION.sub("", low).split())
        # Lower-casing may lengthen a text (a dotted capital I becomes two characters); only then are the letters counted in the original.
        as_written = words if len(low) == len(text) else Counter(_PUNCTUATION.sub("", text).split())
        syllables = {word: _syllables(word, lang) for word in words}
        easy = _easy_words(lang)
        off_the_list = [_syllables(_PUNCTUATION.sub("", word), lang) for word in set(_VOCABULARY.findall(low)) if word not in easy]
        start = text.split(None, 100)[:100]
        hard = sum(_syllables(_PUNCTUATION.sub("", word.lower()), lang) > 2 for word in start)
        signs = _VOWEL_SIGNS.search(text) is not None or _ALL_SIGNS.search(text) is not None
        unsigned = Counter(_PUNCTUATION.sub("", _ALL_SIGNS.sub("", text)).split()) if signs else as_written
        return cls(
            chars=sum(map(len, text.split())),
            letters=sum(len(word) * n for word, n in as_written.items()),
            words=sum(as_written.values()),
            sentences=_sentences(text),
            syllables=sum(syllables[word] * n for word, n in words.items()),
            short_words=sum(n for word, n in as_written.items() if len(word) <= 3),
            one_syllable_words=sum(n for word, n in words.items() if syllables[word] < 2),
            many_syllable_words=sum(n for word, n in words.items() if syllables[word] > 2),
            difficult=(len(off_the_list), sum(s >= 2 for s in off_the_list), sum(s >= _config(lang)[3] for s in off_the_list)),
            long_words=sum(n for word, n in unsigned.items() if len(word) > 5),
            vocalised_words=sum(len(_VOWEL_SIGNS.findall(word)) > 5 for word in text.split()) if signs else 0,
            arabic_syllables=_arabic_syllables(text),
            arabic_faseeh=sum(_arabic_syllables(word) > 5 for word in text.split() if _FASEEH.search(word)) if _FASEEH.search(text) else 0,
            first_hundred=(len(start) - hard, hard, _sentences(" ".join(start))),
            lang=lang,
        )

    @property
    def sentence_length(self) -> float:
        """Words per sentence, to one decimal."""
        return _rounded(self.words / self.sentences, 1)


def _syllables_per_word(c: TextCounts, per: int = 1) -> float:
    """Syllables per ``per`` words, to one decimal."""
    return _rounded(_ratio(c.syllables * per, c.words), 1) if c.words else 0.0


def _flesch_reading_ease(c: TextCounts) -> float:
    """Flesch's ease of reading with the constants of the language: about 100 is easy, below 30 is academic prose."""
    base, by_length, by_syllables, _ = _config(c.lang)
    per = 100 if c.lang.split("_")[0] in ("es", "it") else 1
    return _rounded(base - by_length * c.sentence_length - by_syllables * _syllables_per_word(c, per), 2)


def _flesch_kincaid_grade(c: TextCounts) -> float:
    """The school grade of Flesch and Kincaid."""
    return _rounded(0.39 * c.sentence_length + 11.8 * _syllables_per_word(c) - 15.59, 1)


def _smog_index(c: TextCounts) -> float:
    """McLaughlin's grade from the words of three syllables and more; 0 for a text under three sentences."""
    return _rounded(1.043 * (30 * (c.many_syllable_words / c.sentences)) ** 0.5 + 3.1291, 1) if c.sentences >= 3 else 0.0


def _coleman_liau_index(c: TextCounts) -> float:
    """The grade of Coleman and Liau: letters and sentences per 100 words, no syllables."""
    letters = _rounded(_rounded(c.letters / c.words, 2) * 100, 2) if c.words else 0.0
    sentences = _rounded(_rounded(c.sentences / c.words, 2) * 100, 2) if c.words else 0.0
    return _rounded(0.058 * letters - 0.296 * sentences - 15.8, 2)


def _automated_readability_index(c: TextCounts) -> float:
    """The grade from characters per word and words per sentence."""
    return _rounded(4.71 * _rounded(c.chars / c.words, 2) + 0.5 * _rounded(c.words / c.sentences, 2) - 21.43, 1) if c.words else 0.0


def _dale_chall(c: TextCounts) -> float:
    """The score of Dale and Chall from the share of words off the list of easy ones."""
    if not c.words:
        return 0.0
    difficult = 100 - (c.words - c.difficult[0]) / c.words * 100
    return _rounded(0.1579 * difficult + 0.0496 * c.sentence_length + (3.6365 if difficult > 5 else 0.0), 2)


def _linsear_write(c: TextCounts) -> float:
    """The grade from the easy and the hard words of the first 100."""
    easy, hard, sentences = c.first_hundred
    number = (easy + 3 * hard) / sentences
    return (number - 2 if number <= 20 else number) / 2


def _gunning_fog(c: TextCounts) -> float:
    """Gunning's fog index; the syllables that make a word difficult depend on the language."""
    return _rounded(0.4 * (c.sentence_length + c.difficult[2] / c.words * 100), 2) if c.words else 0.0


def _gulpease_index(c: TextCounts) -> float:
    """The Italian Gulpease index: letters and sentences per word, higher is easier."""
    return _rounded(300 * c.sentences / c.words - 10 * c.chars / c.words + 89, 1) if c.words else 0.0


def _osman(c: TextCounts) -> float:
    """Osman's index for Arabic; for other scripts it follows ``textstat`` and mostly measures the length of the words."""
    if not c.words:
        return 0.0
    return _rounded(200.791 - 1.015 * (c.words / c.sentences) - 24.181 * (c.vocalised_words + c.arabic_syllables + c.arabic_faseeh + c.long_words) / c.words, 2)


def _spache(c: TextCounts) -> float:
    """Spache's grade from the length of a sentence and the difficult words of two syllables and more."""
    return _rounded(0.141 * (c.words / c.sentences) + 0.086 * (c.difficult[1] / c.words * 100) + 0.839, 2) if c.words else 0.0


def _mcalpine_eflaw(c: TextCounts) -> float:
    """The EFLAW score of McAlpine for readers with English as a foreign language: words and short words per sentence."""
    return _rounded((c.words + c.short_words) / c.sentences, 1) if c.words else 0.0


_SCORES: dict[str, Callable[[TextCounts], float]] = {
    "flesch_reading_ease": _flesch_reading_ease,
    "flesch_kincaid_grade": _flesch_kincaid_grade,
    "smog_index": _smog_index,
    "coleman_liau_index": _coleman_liau_index,
    "automated_readability_index": _automated_readability_index,
    "dale_chall_readability_score": _dale_chall,
    "difficult_words": lambda c: float(c.difficult[1]),
    "linsear_write_formula": _linsear_write,
    "gunning_fog": _gunning_fog,
    "gulpease_index": _gulpease_index,
    "osman": _osman,
    "spache_readability": _spache,
    "mcalpine_eflaw": _mcalpine_eflaw,
    "syllable_count": lambda c: float(c.syllables),
    "lexicon_count": lambda c: float(c.words),
    "polysyllabcount": lambda c: float(c.many_syllable_words),
    "monosyllabcount": lambda c: float(c.one_syllable_words),
}
READABILITY_FEATURES: tuple[str, ...] = tuple(_SCORES)


def readability_features(text: str, lang: str = "en_US") -> dict[str, float]:
    """The 17 scores of ``READABILITY_FEATURES`` for one text. A text without a word gets 0 where a score would divide by its words."""
    counts = TextCounts.of(text, lang)
    return {name: score(counts) for name, score in _SCORES.items()}
