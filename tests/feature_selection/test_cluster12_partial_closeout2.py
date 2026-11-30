"""Cluster 12 close-out of PARTIAL rows 12-F93, 12-F96, 12-F97 (audit 2026-11-20)."""

import importlib
import os
import sys

_HERE = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "feature_selection", "_benchmarks", "fs_hybrid")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def test_mdlp_verdict_is_computed_in_code():
    """12-F97: operands collapsing to one bin under raw MDLP while quantile keeps them is CONFIRMED; otherwise REFUTED."""
    mod = importlib.import_module("round4_mdlp_collapse_diag")
    raw, prod, q10 = {"a": 1, "b": 1}, {"a": 1, "b": 6}, {"a": 10, "b": 10}
    confirmed = mod.hypothesis_verdict(["a", "b"], raw, prod, q10)
    assert confirmed.startswith("CONFIRMED") and "production fallback already rescues them: False" in confirmed
    assert mod.hypothesis_verdict(["a", "b"], {"a": 4, "b": 1}, prod, q10).startswith("REFUTED")


def test_smooth_perf_star_and_win_count_share_one_tolerance():
    """12-F93: the printed star and the best-or-tied count use the same module-level tolerance."""
    mod = importlib.import_module("round5_smooth_perf_bench")
    assert mod.TIE_TOL == 5e-4
    src = open(mod.__file__, encoding="utf-8").read()
    assert "1e-9" not in src


def test_mrmrcap_bench_transforms_each_split_once():
    """12-F96: the mrmr-cap bench no longer calls h.transform(Xte) twice per arm."""
    mod = importlib.import_module("round4_hybrid_mrmrcap_bench")
    src = open(mod.__file__, encoding="utf-8").read()
    assert src.count("h.transform(Xte)") == 1


def test_shared_qbin_guards_nan_and_constant_columns():
    """12-F103: the one shared binner gives NaN its own code, and constant or all-NaN columns one bin."""
    import numpy as np

    shared = importlib.import_module("_downstream_shared")
    col = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 5.0, 6.0, 7.0])
    codes = shared.qbin(col, nbins=4)
    assert codes[4] == codes[~np.isnan(col)].max() + 1
    assert shared.qbin(np.ones(5)).tolist() == [0] * 5
    assert shared.qbin(np.full(3, np.nan)).tolist() == [0] * 3
    for name in ("round4_su_seeded_interactions_bench", "round4_tentative_to_cmi_bench"):
        assert importlib.import_module(name)._qbin is shared.qbin


def test_three_bench_downstreams_are_the_shared_evaluators():
    """12-F103: round2_hybrid, round3_realdata and round2_hetero_refine use the one shared evaluator instead of private copies."""
    shared = importlib.import_module("_downstream_shared")
    assert importlib.import_module("round2_hybrid_bench").downstream is shared.downstream_on_cols
    assert importlib.import_module("round3_realdata_bench").downstream is shared.downstream_on_matrix
    assert importlib.import_module("round2_hetero_refine_bench").downstream is shared.lgb_logit_knn_mean_auc
    for name in ("round4_broad_realdata_bench", "round4_hybrid_confirm", "round4_hybrid_tree_bench"):
        assert importlib.import_module(name).downstream is shared.downstream_on_matrix
