"""Regression tests for audit 12-F58..F62: round-4 bench verdicts are computed from the stated rules."""
import importlib
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "feature_selection", "_benchmarks", "fs_hybrid")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _mod(name):
    """Import a bench script by bare module name (the scripts import each other that way)."""
    return importlib.import_module(name)


def test_rescue_confirm_uses_the_designed_threshold_and_guards():
    """12-F59: PASS needs >= +0.05 on the target AND both guards within +/-0.005."""
    v = _mod("round4_mrmr_rescue_confirm").verdict
    assert v(0.045, {"synth": 0.0, "hard_synth": 0.0}).startswith("weak")
    assert v(0.06, {"synth": 0.0, "hard_synth": 0.0}) == "ROBUST rescue win"
    assert v(0.06, {"synth": -0.02, "hard_synth": 0.0}).startswith("KILL")


def test_hybrid_tree_verdict_is_computed_over_seeds():
    """12-F60: the PASS/KILL rule of the docstring is evaluated in code."""
    mod = _mod("round4_hybrid_tree_bench")
    rows = []
    for seed in (0, 1):
        for bed, gain in (("madelon", 0.03), ("synth", 0.0)):
            rows.append(dict(bed=bed, seed=seed, variant="notree", auc_mean=0.8))
            for v in mod.VARIANTS:
                g = gain if v != "gate_rawmed" else 0.0
                if v == "gate_relmed" and bed == "synth":
                    g = -0.02
                rows.append(dict(bed=bed, seed=seed, variant=v, auc_mean=0.8 + g))
    res = mod.verdict(pd.DataFrame(rows))
    assert res["gate_synergy"] == "PASS"
    assert res["gate_relmed"].startswith("KILL") and "synth regressed" in res["gate_relmed"]
    assert res["gate_rawmed"].startswith("KILL") and "madelon gain" in res["gate_rawmed"]


def test_paired_win_requires_delta_above_per_seed_spread():
    """12-F61: a +0.006 mean delta whose per-seed SD is larger is not a WIN."""
    from _win_rule import paired_win

    def frame(deltas):
        """Build rows with a keep_all reference and a candidate shifted by the given per-seed deltas."""
        rows = []
        for s, d in enumerate(deltas):
            rows += [dict(seed=s, variant="keep_all", auc_mean=0.8), dict(seed=s, variant="x", auc_mean=0.8 + d)]
        return pd.DataFrame(rows)

    assert paired_win(frame([0.006, 0.006]), "x")[2] is True
    noisy = paired_win(frame([0.02, -0.008]), "x")
    assert noisy[0] >= 0.005 and noisy[2] is False
    assert paired_win(frame([0.01]), "x")[2] is False  # a single seed has no variance estimate


def test_median_gated_summary_reports_mean_and_sd():
    """12-F62: the bench aggregates several seeds instead of one split."""
    mod = _mod("round4_fe_median_gated_bench")
    assert len(mod.SEEDS) >= 3
    per = [{k: g for k in mod.KINDS} for g in (0.1, 0.3)]
    m, sd = mod.summarize(per)["product"]
    assert np.isclose(m, 0.2) and np.isclose(sd, np.std([0.1, 0.3], ddof=1))


def test_rescue_bench_documents_the_real_default_cap():
    """12-F58: the docstring no longer claims the MRMR cap is 60."""
    mod = _mod("round4_mrmr_rescue_bench")
    assert "fe_synergy_screen_max_features=60" not in mod.__doc__
    assert "250" in mod.__doc__
