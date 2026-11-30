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
