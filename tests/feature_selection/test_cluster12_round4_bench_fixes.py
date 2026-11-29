"""Regression tests for audit 12-F63..F75: round-4 bench helpers and the run_experiment grid runner."""
import importlib
import os
import sys

import numpy as np
import pandas as pd
import pytest

from tests._bench_ast import parse_script, referenced_names

_HERE = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "feature_selection", "_benchmarks", "fs_hybrid")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _mod(name):
    """Import a bench script by bare module name (the scripts import each other that way)."""
    return importlib.import_module(name)


def test_failed_strategies_get_their_own_results_section():
    """12-F64: a failed strategy's error reaches results.md instead of vanishing as NaN."""
    mod = _mod("round4_broad_realdata_bench")
    df = pd.DataFrame(
        [
            dict(dataset="d", strategy="all", n=3, error=None),
            dict(dataset="d", strategy="hybrid", n=-1, error="ValueError: a|b"),
        ]
    )
    text = "\n".join(mod.failed_strategy_lines(df))
    assert "hybrid" in text and "ValueError: a/b" in text and "| d | all |" not in text
    assert mod.failed_strategy_lines(df.drop(columns="error")) == []


def test_permodel_failure_row_is_recorded_and_earlier_rows_survive(tmp_path):
    """12-F65: a bed failing twice becomes an error row, and rows are appended as they finish."""
    mod = _mod("round4_permodel_emit_bench")
    calls = []

    def runner(name, X, y, seed):
        """Fail every time for bed 'bad', succeed otherwise."""
        calls.append((name, seed))
        if name == "bad":
            raise MemoryError("oom")
        return dict(bed=name, seed=seed, base_mean=0.5)

    path = str(tmp_path / "rows.csv")
    for name in ("good", "bad", "good2"):
        mod.append_row(path, mod.run_with_retry(name, None, None, 0, runner=runner, sleep=lambda s: None))
    assert calls.count(("bad", 0)) == 2  # one retry, then give up
    assert pd.read_csv(path).bed.tolist() == ["good", "good2"]
    failed = pd.read_csv(path + ".failed.csv")
    assert failed.bed.tolist() == ["bad"] and "MemoryError" in failed.error[0]


def test_empty_selection_scores_nan_not_the_first_column():
    """12-F66: an empty selection has no AUC."""
    X = pd.DataFrame({"a": [0.0, 1.0, 0.5, 0.2] * 5, "b": [1.0, 0.0, 0.3, 0.9] * 5})
    y = pd.Series([0, 1, 0, 1] * 5)
    cmi_bench = _mod("round4_tentative_to_cmi_bench")
    assert np.isnan(cmi_bench.downstream(X[[]], X[[]], y, y))
    protected = _mod("round4_prior_protected_rfecv_bench")
    auc, n = protected.downstream(X, X, y, y, ["missing"])
    assert np.isnan(auc) and n == 0


def test_products_added_flags_a_noop_engineer_products():
    """12-F67: zero products added means the "+cooccur_fe" set equals its base set."""
    from _downstream_shared import products_added

    seed_bench = _mod("round4_tree_seed_bench")
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert products_added(X, seed_bench.engineer_products(X, [("a", "zzz")])) == 0
    assert products_added(X, seed_bench.engineer_products(X, [("a", "b")])) == 1


def test_operand_recall_is_an_exact_part_match():
    """12-F69: ``op_a`` is not recovered by ``op_ab__x__z``."""
    f = _mod("round4_su_seeded_interactions_bench").operand_recall
    assert f(["op_ab__x__z"], ["op_a", "op_b"]) == 0
    assert f(["op_a__x__op_b"], ["op_a", "op_b"]) == 2
    assert f(["op_a", "noise"], ["op_a", "op_b"]) == 1


def test_su_screen_still_ranks_the_true_pair_first():
    """12-F69: the two-sort joint-SU screen finds a pure XOR pair among noise."""
    f = _mod("round4_su_seeded_interactions_bench")
    X, y, truth = f.make_pure_interaction(n=2000, p_noise=6, seed=0)
    pairs, _ = f.pairwise_su_screen(X, y, top_k=3)
    assert {pairs[0][2], pairs[0][3]} == set(truth["operands"])


def test_cmi_permutation_null_reuses_the_fixed_entropies():
    """12-F70: passing the precomputed H(Y,Z) / H(Z) changes nothing numerically."""
    m = _mod("round4_tentative_to_cmi_bench")
    rng = np.random.default_rng(0)
    xb, yb, zb = (rng.integers(0, 4, 300).astype(np.int64) for _ in range(3))
    hyz, hz = m._entropy(m._joint(yb, zb)), m._entropy(zb)
    assert m.cmi(xb, yb, zb) == pytest.approx(m.cmi(xb, yb, zb, hyz, hz))


def _run_experiment():
    """Import the run_experiment module by its package path."""
    return importlib.import_module("mlframe.feature_selection._benchmarks.fs_hybrid.run_experiment")


def test_run_grid_rejects_several_cv_seeds(tmp_path):
    """12-F75: several cv_seeds would write the same (arm, scenario, dataset_seed) once per cv_seed."""
    with pytest.raises(ValueError, match="exactly one cv_seed"):
        _run_experiment().run_grid(scenarios=[], dataset_seeds=[0], cv_seeds=[0, 1], results_path=str(tmp_path / "r.jsonl"))


def test_a_failing_bed_is_recorded_and_does_not_abort_the_grid(tmp_path):
    """12-F73: bed setup failures become failed null-arm cells and the next bed still runs."""
    mod = _run_experiment()
    seen = []

    def bad(seed):
        """Generator that always fails."""
        seen.append(seed)
        raise RuntimeError("generator broke")

    path = str(tmp_path / "r.jsonl")
    executed = mod.run_grid(scenarios=[("bad1", bad), ("bad2", bad)], dataset_seeds=[0], cv_seeds=[0], results_path=path)
    assert executed == 2 and seen == [0, 0]
    records = mod.JsonlCellStore(path).load()
    assert {r["scenario"] for r in records} == {"bad1", "bad2"}
    assert records and all(r["status"] == "error" and "bed setup failed" in r["error"] for r in records)


def test_null_arm_panel_is_fitted_once_per_distinct_column_list(monkeypatch):
    """12-F72: the null arm's identical selections share one panel fit and its fits are counted once."""
    mod = _run_experiment()
    calls = []

    def fake_panel(x_train, y_train, x_test, y_test, cols):
        """Count calls and return a minimal panel block."""
        calls.append(tuple(cols))
        return {"models": {"lgbm": {"brier": 0.2, "roc_auc": 0.7}}, "n_model_fits": 3, "base_rate": {}}

    monkeypatch.setattr(mod, "fit_and_score_panel", fake_panel)
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = np.tile([0, 1], 30)
    roster = mod.build_arm_roster(4, relevant=["a"])
    spec = mod.CellSpec(scenario="s", arm=mod.NULL_ARM, dataset_seed=0, cv_seed=0, protocol_version=mod.PROTOCOL_VERSION, config={})
    rec = mod.run_cell(spec, roster[mod.NULL_ARM], x, y, x, y, {"relevant": ["a"]})
    assert rec["status"] == "ok", rec.get("error")
    assert len(calls) == len(set(calls)) == 1
    assert rec["n_model_fits_panel"] == 3


def test_default_beds_declare_the_plural_quadratic_operands_key():
    """12-F77: every bed truth uses ``quadratic_operands`` and none the singular spelling."""
    for modname, make in (("synth", "make_dataset"), ("hard_synth", "make_hard_dataset")):
        truth = getattr(_mod(modname), make)(n_samples=300, seed=0)[2]
        assert "quadratic_operands" in truth and "quadratic_operand" not in truth


def test_sweep_builds_each_bed_once_per_size_and_seed(monkeypatch):
    """12-F78: the SCM bed does not depend on the arm, so repeated points reuse one build."""
    from mlframe.feature_selection._benchmarks.fs_hybrid import _scm_beds, sweep_recovery_vs_n as sweep

    calls = []
    real = _scm_beds.build_scm_bed

    def counting(bed, seed, n_samples):
        """Count builds then delegate."""
        calls.append((bed, seed, n_samples))
        return real(bed, seed=seed, n_samples=n_samples)

    monkeypatch.setattr(_scm_beds, "build_scm_bed", counting)
    sweep._cached_bed.cache_clear()
    for _ in range(3):
        sweep._cached_bed(sweep.DEFAULT_BED, 200, 0)
    assert len(calls) == 1


def test_noise_floor_plateau_compares_max_against_a_max_null():
    """12-F84: the real max-over-j gain is judged against the percentile of each permutation's own max."""
    m = _mod("round4_noise_floor_bench")
    grid = [1, 2, 4, 8]
    rng = np.random.default_rng(0)
    perm = rng.normal(0.0, 0.01, size=(40, 4))
    flat = np.array([0.7, 0.7, 0.7, 0.7])
    rising = np.array([0.6, 0.7, 0.8, 0.9])
    assert m.noise_floor_plateau(grid, flat, perm)[0] == 1  # nothing beyond the first N beats the noise
    assert m.noise_floor_plateau(grid, rising, perm)[0] == 8  # keeps climbing past the noise to the end
    # the family-wise envelope at i=0 is the percentile of the per-permutation max over j, not a per-j percentile
    expected = float(np.percentile((perm[:, 1:] - perm[:, [0]]).max(axis=1), 95.0))
    assert m.noise_floor_plateau(grid, flat, perm)[3][0] == pytest.approx(expected)


def test_effective_alpha_reflects_the_permutation_count():
    """12-F84: three permutations cannot resolve a 5% level."""
    m = _mod("round4_noise_floor_bench")
    assert m.effective_alpha(3) == pytest.approx(0.25)
    assert m.effective_alpha(200) == pytest.approx(0.05)


def test_campaigns_share_one_cell_runner_and_summary(capsys):
    """12-F80: both largeN campaigns evaluate and summarise through the shared helpers."""
    from mlframe.feature_selection._benchmarks.fs_quality import _bench_shared as shared

    class _Sel:
        """Selector stub that supports exactly columns 0 and 1."""

        def fit(self, X, y):
            """Accept the training data."""
            return self

        def get_support(self, indices=True):
            """Return the supported column indices."""
            return np.array([0, 1])

    def dgp(n, p, scenario, seed):
        """Tiny deterministic DGP with columns 0 and 1 relevant."""
        return np.zeros((n, p)), np.zeros(n), [0, 2]

    row = shared.evaluate_cell("default", "regression", 100, 5, 0, dgp, lambda v, s, seed: _Sel(), lambda *a: 0.5)
    assert row["tp"] == 1 and row["precision"] == 0.5 and row["recall"] == 0.5 and row["holdout_score"] == 0.5
    shared.print_campaign_summary([row, dict(row, variant="jmim", seed=0)], {"default": {}, "jmim": {}}, lambda r: 0.5, 8, ["[verdict] x"])
    out = capsys.readouterr().out
    assert "jmim: holdout W/T/L = 0/1/0" in out and out.rstrip().endswith("[verdict] x")
    for name in ("mrmr_largeN_campaign", "mrmr_largeN_campaign2_jmim_threshold"):
        used = referenced_names(parse_script(os.path.join(os.path.dirname(shared.__file__), name + ".py")))
        assert {"evaluate_cell", "print_campaign_summary", "run_cells"} <= used
