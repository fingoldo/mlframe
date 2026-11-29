"""The older Chao-Shen entropy forms agree with the shared estimator ``chao_shen_entropy_from_counts`` wherever a category repeats.

``entropy_chao_shen`` (info_theory, from a normalised frequency vector) and the private ``_chao_shen_entropy_from_counts`` (info_theory._class_mi_kernels) predate the shared estimator.
They apply the same coverage correction, so on every count vector with at least one repeated category the three give the same entropy. They differ only when every observed category is a
singleton: the shared estimator then falls back to the plug-in entropy, the older forms use the coverage ``(n - 1) / n`` (Chao and Shen's rule of lowering one singleton).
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


def test_the_forms_differ_only_when_every_category_is_a_singleton():
    """All singletons: the shared estimator is the plug-in entropy log(k), the older forms apply the coverage (n-1)/n and give a larger value (the two conventions are listed for the owner)."""
    counts = np.ones(7, dtype=np.int64)
    assert chao_shen_entropy_from_counts(counts) == pytest.approx(np.log(7.0))
    older = _chao_shen_entropy_from_counts(counts, 7)
    assert older == pytest.approx(entropy_chao_shen(counts / 7.0, 7)) and older > np.log(7.0)
