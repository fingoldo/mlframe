"""Regression tests for audit 32-F23/F24: benchmark verdicts no longer follow only from how their fixtures are built."""

import numpy as np


def test_multiclass_auc_bench_has_an_independent_check():
    """32-F23: real sklearn models on make_classification data give per-mode rank correlations with balanced accuracy."""
    from mlframe.training.baselines._benchmarks.bench_multiclass_auc_averaging import independent_check

    out = independent_check(seeds=(0,))
    assert len(out["rows"]) == 2
    assert {"macro_mean_spearman", "weighted_mean_spearman", "macro_tracks_at_least_as_well"} <= set(out)
    assert np.isfinite(out["macro_mean_spearman"]) and np.isfinite(out["weighted_mean_spearman"])


def test_dedup_decision_needs_wins_in_redundant_scenarios_and_no_loss_when_clean():
    """32-F24: the default flips ON only when every redundant scenario is won and the clean pool does not get worse."""
    from mlframe.training._benchmarks.bench_ct_ensemble_residual_dedup import SCENARIOS, decide

    assert set(SCENARIOS) == {"clean", "mild", "heavy"} and SCENARIOS["clean"]["n_dup"] == 0

    def rows(win, full=1.0, dedup=1.0, n=6):
        """Rows with a fixed win pattern and RMSE pair."""
        return [dict(dedup_wins=i < win, rmse_full=full, rmse_dedup=dedup) for i in range(n)]

    assert decide({"clean": rows(0), "mild": rows(5), "heavy": rows(6)}) == "ON"
    assert decide({"clean": rows(0), "mild": rows(2), "heavy": rows(6)}) == "OFF"
    assert decide({"clean": rows(0, dedup=1.01), "mild": rows(5), "heavy": rows(6)}) == "OFF"
