"""The Chao-Shen entropy forms are one estimator: ``entropy_chao_shen`` and ``_chao_shen_entropy_from_counts`` evaluate the shared ``chao_shen_entropy_from_counts``.

``entropy_chao_shen`` (info_theory, from a normalised frequency vector) and the private ``_chao_shen_entropy_from_counts`` (info_theory._class_mi_kernels) used to carry their own copies. On a vector in which
every observed category is a singleton the copies used the coverage ``(n - 1) / n`` (3.0040 for seven singletons) while the shared estimator, the one the selection uses, falls back to the plug-in entropy
(``log 7``); they now all return the shared estimator's value.
"""

import numpy as np
import pytest

from mlframe.feature_selection.filters._chao_shen import chao_shen_entropy_from_counts
from mlframe.feature_selection.filters.info_theory._class_mi_kernels import _chao_shen_entropy_from_counts
from mlframe.feature_selection.filters.info_theory._entropy_kernels import entropy_chao_shen


def _count_vectors(n_vectors: int = 200) -> list:
    """Random count vectors with zeros, singletons and repeated categories; vectors whose every observed category is a singleton are left out."""
    rng = np.random.default_rng(0)
    out = []
    while len(out) < n_vectors:
        k = int(rng.integers(1, 30))
        counts = rng.integers(0, 40 if len(out) % 2 else 3, size=k).astype(np.int64)
        if counts.sum() > 0 and counts.max() > 1:
            out.append(counts)
    return out


def test_the_older_forms_equal_the_shared_estimator_when_a_category_repeats():
    """200 count vectors: the private count form and the frequency-vector form equal the shared estimator."""
    vectors = _count_vectors()
    assert len(vectors) == 200
    for counts in vectors:
        n = int(counts.sum())
        shared = chao_shen_entropy_from_counts(counts)
        assert _chao_shen_entropy_from_counts(counts, n) == pytest.approx(shared, rel=1e-12, abs=1e-12)
        assert entropy_chao_shen(counts / n, n) == pytest.approx(shared, rel=1e-12, abs=1e-12)


def test_the_forms_agree_when_every_category_is_a_singleton():
    """All singletons: the coverage is zero, so every form is the plug-in entropy log(k) (the retired copies returned 3.0040 for seven singletons)."""
    counts = np.ones(7, dtype=np.int64)
    expected = np.log(7.0)
    assert chao_shen_entropy_from_counts(counts) == pytest.approx(expected)
    assert _chao_shen_entropy_from_counts(counts, 7) == pytest.approx(expected)
    assert entropy_chao_shen(counts / 7.0, 7) == pytest.approx(expected)
