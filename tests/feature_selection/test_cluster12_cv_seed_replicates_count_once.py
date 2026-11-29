"""12-F14 / 12-F15: several cv_seed records of one dataset seed count once in the tail gap and in the stability sets."""

from mlframe.feature_selection._benchmarks.fs_hybrid._stability import selection_sets
from mlframe.feature_selection._benchmarks.fs_hybrid._tail_gap import TAIL_ISOLATION_BED, tail_gap_rows


def _rec(arm, seed, cv, cols, scenario="s"):
    """One ok record with a stored selection at K label 1k."""
    return {"status": "ok", "arm": arm, "scenario": scenario, "dataset_seed": seed, "cv_seed": cv, "selected": {"1k": {"status": "ok", "columns": cols}}}


def test_selection_sets_one_per_dataset_seed_lowest_cv_seed():
    """Three cv replicates of dataset 0 and one of dataset 1 give two sets, the lowest cv_seed's columns for dataset 0."""
    recs = [_rec("a", 0, 2, ["z"]), _rec("a", 0, 0, ["x"]), _rec("a", 0, 1, ["y"]), _rec("a", 1, 0, ["x"])]
    sets = selection_sets(recs, "a", "s", "1k")
    assert [(s.dataset_seed, s.columns) for s in sets] == [(0, ("x",)), (1, ("x",))]


def test_tail_gap_counts_datasets_not_cv_replicates():
    """n_seeds is the number of dataset seeds even with several cv seeds each."""
    cols = ["f0", "f1"]
    recs = [_rec("a", s, cv, cols, scenario=TAIL_ISOLATION_BED) for s in (0, 1) for cv in (0, 1, 2)]
    rows = tail_gap_rows(recs, "1k")
    assert rows and rows[0].n_seeds == 2
