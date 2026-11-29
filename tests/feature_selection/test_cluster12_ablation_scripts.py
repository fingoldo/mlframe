"""12-F40 / 12-F41: the aggregation ablation judges its range against a permutation null; the parity script records a failed run instead of losing all rows."""

import numpy as np

from mlframe.feature_selection._benchmarks.fs_hybrid import ablation_rfecv_aggregation as agg
from mlframe.feature_selection._benchmarks.fs_hybrid import ablation_rfecv_parity as par


def _grid(effects, n_seeds=8, noise=0.05, seed=0):
    """``{config: {seed: recall}}`` with a fixed per-configuration effect plus per-seed noise shared across configurations."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(scale=noise, size=n_seeds)
    return {("r", str(i)): {s: 0.5 + e + shared[s] + rng.normal(scale=0.005) for s in range(n_seeds)} for i, e in enumerate(effects)}


def test_permutation_p_separates_a_real_effect_from_none():
    """Identical configurations give a large p; one clearly better configuration gives a small p."""
    assert agg.range_permutation_p(_grid([0.0] * 6, seed=1)) > 0.2
    assert agg.range_permutation_p(_grid([0.0] * 5 + [0.2])) < 0.01


def test_permutation_p_is_nan_without_paired_seeds():
    """A single configuration or fewer than two shared seeds has no paired comparison."""
    assert np.isnan(agg.range_permutation_p({("r", "0"): {0: 1.0}}))
    assert np.isnan(agg.range_permutation_p({("r", "0"): {0: 1.0}, ("r", "1"): {1: 0.5}}))


def test_parity_main_survives_a_failing_fit(monkeypatch, tmp_path, capsys):
    """One seed raising leaves the others in the output file and an error row for the failed one."""
    import json

    def fake(kind, seed, bed, rows):
        """Fail for one seed of one estimator."""
        if kind == "logistic" and seed == 1:
            raise RuntimeError("boom")
        return {"estimator": kind, "seed": seed, "n_selected": 2, "recall": 1.0, "precision": 1.0, "selected": ["a"], "answer": ["a"]}

    monkeypatch.setattr(par, "_run_one", fake)
    out = tmp_path / "o.json"
    par.main(["--seeds", "2", "--out", str(out)])
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert len(rows) == 4 and next(r for r in rows if "error" in r)["seed"] == 1
