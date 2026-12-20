"""The two-class branch of ``mdlp_weighted_root_rejects_tab`` decides every root as the general per-class scan does."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _numba_utils_mdlp_weighted as W
from mlframe.feature_selection.filters._mdlp_weighted_groups import log_table
from mlframe.feature_selection.filters.supervised_binning import _sorted_by_x


def _columns(seed: int) -> list:
    """Sorted ``(x, y)`` pairs: continuous, heavy-tie, three-valued and 70-percent-zero columns against noise, threshold and flipped binary targets of several base rates."""
    rng = np.random.default_rng(seed)
    out = []
    for j in range(48):
        n = int(rng.choice([3000, 25000, 50001]))
        x = rng.standard_normal(n).astype(np.float32)
        kind = j % 4
        if kind == 1:
            x = (np.round(x * 40) / 40).astype(np.float32)
        elif kind == 2:
            x = np.round(x * 1.5).astype(np.float32)
        elif kind == 3:
            x = np.where(rng.random(n) < 0.7, 0.0, x).astype(np.float32)
        y = (rng.random(n) < rng.choice([0.03, 0.3, 0.5])).astype(np.int64)
        if j % 3 == 0:
            y[x > rng.uniform(0.5, 2.5)] = 1
        out.append(_sorted_by_x(x, y))
    return out


@pytest.mark.parametrize("seed", [0, 1])
def test_two_class_branch_decides_as_the_general_scan(seed):
    """For every column, size floor and alpha (a sweep that brackets each column's own p-value, so a gain differing in its value would flip a verdict) the two-class branch (``n_classes_total=2``)
    and the general scan (``n_classes_total=3``: the empty third class is skipped, so the same data goes through the per-class loop) give the same verdict."""
    rejected = accepted = 0
    for xs, ys in _columns(seed):
        tab = log_table(xs.shape[0])
        for min_split in (5, 200):
            for alpha in (1e-12, 1e-6, 1e-3, 0.05, 0.5):
                for analytic_n in (1000, 10**9):
                    two = W.mdlp_weighted_root_rejects_tab(xs, ys, 2, min_split, 8, alpha, analytic_n, 5.0, tab)
                    general = W.mdlp_weighted_root_rejects_tab(xs, ys, 3, min_split, 8, alpha, analytic_n, 5.0, tab)
                    assert two == general
                    rejected += two
                    accepted += not two
    assert rejected and accepted  # both verdicts were exercised


def test_two_class_scan_counts_cells_and_candidates():
    """The scan's cells are the runs of equal values and its candidates the class boundaries between cells that keep the size floor."""
    xs = np.array([0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
    ys = np.array([0, 1, 1, 1, 0, 0, 0, 1])
    tab = log_table(8)
    gain, n_cand, n_cells = W._two_class_root_scan(xs, ys, int(ys.sum()), 1, tab, 1.0, 0.0)
    assert n_cells == 6
    # largest label of the cell before vs smallest of the cell after: 0.0|1.0 1 vs 1 no; 1.0|2.0 1 vs 0 yes; 2.0|3.0 1 vs 0 yes; 3.0|4.0 0 vs 0 no; 4.0|5.0 0 vs 1 yes
    assert n_cand == 3
    assert np.isfinite(gain)
