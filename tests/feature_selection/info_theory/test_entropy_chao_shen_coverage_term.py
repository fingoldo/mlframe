"""The coverage term ``1 - (1 - p)^n`` of the Chao-Shen entropy is evaluated safely where it matters: it never underflows on real counts (AUD23-26 pin)."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters.info_theory._entropy_kernels import entropy_chao_shen


def _reference(counts: np.ndarray) -> float:
    """Chao-Shen entropy with the coverage term from ``log1p`` / ``expm1`` (no cancellation for small p)."""
    n = int(counts.sum())
    f1 = int((counts == 1).sum())
    c_hat = (n - 1.0) / n if f1 >= n and n > 1 else (1.0 if f1 >= n else 1.0 - f1 / n)
    h = 0.0
    for c in counts[counts > 0]:
        p = c_hat * c / n
        lam = -np.expm1(n * np.log1p(-p)) if p < 1.0 else 1.0
        term = -p * np.log(p)
        h += term / lam if lam > 1e-12 else term
    return float(h)


@pytest.mark.parametrize("n", [50, 5_000, 1_000_000, 100_000_000])
def test_all_singletons_and_a_big_bin(n):
    """The smallest possible p (one row of ``n``) keeps lam >= 1 - exp(-c_hat): the naive power is exact here, for any ``n``."""
    counts = np.array([n - 40] + [1] * 40, dtype=np.int64)
    freqs = counts / counts.sum()
    assert entropy_chao_shen(freqs, int(counts.sum())) == pytest.approx(_reference(counts), rel=1e-9)


def test_single_bin_has_zero_entropy():
    """One occupied bin: p_tilde reaches 1, lam is exactly 1 and the entropy is 0."""
    assert entropy_chao_shen(np.array([1.0]), 1000) == 0.0


def test_uniform_bins_match_the_reference():
    """Many equally filled bins (the common case of a binned column) agree with the log1p reference."""
    counts = np.full(64, 1_000, dtype=np.int64)
    freqs = counts / counts.sum()
    assert entropy_chao_shen(freqs, int(counts.sum())) == pytest.approx(_reference(counts), rel=1e-12)
