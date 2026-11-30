"""Cluster 12 close-out of PARTIAL rows 12-F93, 12-F96, 12-F97 (audit 2026-11-20)."""

import ast
import contextlib
import importlib
import io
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
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.run(seeds=range(2), ngrid=list(range(2, 12, 2)))
    lines = buf.getvalue().splitlines()
    counts_line = next(ln for ln in lines if ln.startswith("per-curve best-or-tied counts"))
    counts = ast.literal_eval(counts_line.split(":", 1)[1].strip())
    start = next(i for i, ln in enumerate(lines) if ln.startswith("curve")) + 1
    curve_rows = lines[start : start + 5]
    stars = [sum(cell.endswith("*") for cell in row.split()[1:]) for row in curve_rows]
    assert len(stars) == 5
    assert min(stars) >= 1
    assert sum(stars) == sum(counts.values())


def test_mrmrcap_bench_transforms_each_split_once(monkeypatch):
    """12-F96: the mrmr-cap bench no longer calls h.transform(Xte) twice per arm."""
    mod = importlib.import_module("round4_hybrid_mrmrcap_bench")
    import numpy as np
    import pandas as pd

    transformed: list[int] = []

    class _Selector:
        """Records the row count of every ``transform`` call."""

        def __init__(self, **kwargs):
            """Accept and ignore the selector settings."""

        def fit(self, X, y):
            """Fit nothing."""
            return self

        def transform(self, X):
            """Record the row count and pass the frame through."""
            transformed.append(len(X))
            return np.asarray(X)

    monkeypatch.setattr(mod, "HybridSelector", _Selector)
    monkeypatch.setattr(mod, "downstream", lambda *a: {"lgbm": 0.5})
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((100, 3)))
    y = np.array([0, 1] * 50)
    mod.run("stub", X, y, seeds=(0,))
    n_test, n_train = 40, 60
    assert sorted(transformed) == [n_test] * len(mod.ARMS) + [n_train] * len(mod.ARMS)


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
