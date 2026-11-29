"""12-F45: the richops bench repeats each verdict over several splits and reports the paired standard error of a gain."""

import sys
from pathlib import Path

import numpy as np
import pytest

_FS_HYBRID = Path(__file__).resolve().parents[2] / "src/mlframe/feature_selection/_benchmarks/fs_hybrid"


@pytest.fixture(scope="module")
def bench():
    """Import the bench with its sibling modules on the path."""
    sys.path.insert(0, str(_FS_HYBRID))
    try:
        import fe_richops_bench
    finally:
        sys.path.remove(str(_FS_HYBRID))
    return fe_richops_bench


def test_seed_gain_se_is_the_paired_standard_error(bench):
    """Mean and sd/sqrt(n) of the per-seed gains; a single seed has no SE."""
    mean, se = bench.seed_gain_se([0.01, 0.03, 0.02])
    assert mean == pytest.approx(0.02) and se == pytest.approx(0.01 / np.sqrt(3))
    assert np.isnan(bench.seed_gain_se([0.5])[1])


def test_default_seed_set_has_more_than_one_split(bench):
    """The default repeats over at least two splits."""
    assert len(bench.SEEDS) >= 2


def test_designed_bed_depends_on_the_seed(bench):
    """Different seeds give different designed frames, so the repeat is a real replicate."""
    a, _ = bench.make_designed("ratio", n=200, seed=0)
    b, _ = bench.make_designed("ratio", n=200, seed=1)
    assert not np.array_equal(a.to_numpy(), b.to_numpy())
