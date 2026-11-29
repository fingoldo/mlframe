"""The joint's bias in the prevalence ratio is the larger of the Miller-Madow term and the shuffle estimate (``permutation_mi_bias``), so a sparse operand table cannot make an engineered column that carries all the
information read as 83 percent of it (F2 scaled profile at uniform binning: ratio 0.83 -> 1.15 on the same numbers)."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_gates import mm_debiased_prevalence_ratio, permutation_mi_bias


def _codes(n: int = 10000, k: int = 22, seed: int = 0):
    """Two operand codes, their joint, and a ten-class target that depends on the pair only through a one-dimensional function of it."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, k, n), rng.integers(0, k, n)
    f = np.sin(a / 3.0) * (b / k)
    noisy = f + 1.5 * rng.standard_normal(n)  # the target depends on the pair through f, under heavy noise (the F2 scaled profile: a**2 / b dominates y)
    y = np.minimum((np.argsort(np.argsort(noisy)) * 10) // n, 9)  # ten balanced quantile classes
    return a * k + b, y, f


def test_the_shuffle_bias_is_larger_than_the_miller_madow_term_on_a_sparse_table():
    """About two observations per cell: the plug-in bias of the joint exceeds ``(K - 1)(k_y - 1) / 2n``."""
    joint, y, _ = _codes()
    kj = np.unique(joint).size
    mm = (kj - 1) * (np.unique(y).size - 1) / (2 * joint.size)
    assert permutation_mi_bias(joint, y) > mm


def test_the_shuffle_bias_of_a_one_dimensional_code_is_the_miller_madow_term():
    """A dense table (22 cells, 10000 rows): the two agree to a few percent."""
    _, y, f = _codes()
    codes = np.minimum((np.argsort(np.argsort(f)) * 22) // f.size, 21)
    mm = (22 - 1) * (np.unique(y).size - 1) / (2 * f.size)
    assert permutation_mi_bias(codes, y) == pytest.approx(mm, rel=0.35)


def test_the_ratio_with_the_shuffle_bias_is_not_below_the_plain_ratio():
    """The shuffle estimate can only lower the debiased denominator: the ratio with the codes is never smaller than without them (and is larger on the sparse table)."""
    joint, y, _ = _codes()
    n = joint.size
    kw = dict(k_eng=22, k_joint=int(np.unique(joint).size), k_y=int(np.unique(y).size), n=n)
    best_mi, pair_mi = 0.30, 0.52
    plain = mm_debiased_prevalence_ratio(best_mi, pair_mi, **kw)
    shuffled = mm_debiased_prevalence_ratio(best_mi, pair_mi, joint_codes=joint, y_codes=y, **kw)
    assert shuffled >= plain


def test_many_rows_keep_the_miller_madow_reading():
    """Above ``PERMUTATION_BIAS_MAX_ROWS`` the codes are ignored: the ratio equals the plain one."""
    from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_gates as G

    rng = np.random.default_rng(1)
    n = G.PERMUTATION_BIAS_MAX_ROWS + 1000
    joint, y = rng.integers(0, 50, n), rng.integers(0, 10, n)
    kw = dict(k_eng=22, k_joint=50, k_y=10, n=n)
    assert mm_debiased_prevalence_ratio(0.2, 0.3, joint_codes=joint, y_codes=y, **kw) == mm_debiased_prevalence_ratio(0.2, 0.3, **kw)
