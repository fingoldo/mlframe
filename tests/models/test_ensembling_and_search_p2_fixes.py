"""Regression tests for audit 2026-11-30 findings 35-F2..35-F10 (ensembling and optimization search)."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_regression_split_predictions_unwrap_tuple_members():
    """35-F2: level >= 1 regression members arrive as ``(entry, train_df, val_df, test_df)`` tuples and must not raise."""
    from mlframe.models.ensembling.process_method import _split_member_predictions

    a = SimpleNamespace(val_preds=np.arange(3.0))
    b = SimpleNamespace(val_preds=None)
    mask, preds = _split_member_predictions([(a, None, None, None), (b, None, None, None)], "val", True, False)
    assert mask == [True, False]
    assert len(preds) == 1


def test_precomputed_weights_not_reused_at_higher_levels():
    """35-F3: level-0 member weights must not be applied to the level >= 1 flavour ensembles."""
    from mlframe.models.ensembling import score_levels

    seen = []

    def fake_process(*args, **kw):
        """Stand-in for the real per-level processing: records the call."""
        seen.append((kw["ensembling_level"], kw["precomputed_weights"]))
        return (f"m L{kw['ensembling_level']}", SimpleNamespace(), None)

    params = dict(precomputed_weights=np.ones(2), custom_ice_metric=None, custom_rice_metric=None, kwargs=None)
    score_levels.run_ensembling_levels(
        res={},
        level_models_and_predictions=[],
        ensembling_methods=["arithm"],
        max_ensembling_level=2,
        effective_n_jobs=1,
        base_params=params,
        process_fn=fake_process,
        parallel_run_fn=None,
    )
    assert [lvl for lvl, _ in seen] == [0, 1]
    assert seen[0][1] is not None and seen[1][1] is None


def test_leaderboard_reads_real_tuple_results():
    """35-F4: score_ensemble values are tuples; the leaderboard must unwrap the entry before reading metrics."""
    from mlframe.models.ensembling import _build_votenrank_leaderboard_from_results

    entry = SimpleNamespace(metrics={"val": {"roc_auc": 0.9}, "test": {"roc_auc": 0.1}})
    entry2 = SimpleNamespace(metrics={"val": {"roc_auc": 0.8}})
    lb = _build_votenrank_leaderboard_from_results({"arithm": (entry, None, None, None), "harm": (entry2, None, None, None)}, is_regression=False)
    assert lb is not None
    assert set(lb.table.index) == {"arithm", "harm"}


def test_stack_member_predictions_skips_multiclass():
    """35-F5: (N, K>2) members must not produce an (N*K, M) matrix."""
    from mlframe.models.ensembling.process_method import _stack_member_predictions

    res = SimpleNamespace()
    p = np.full((5, 4), 0.25)
    _stack_member_predictions([p, p], res)
    assert not hasattr(res, "member_test_preds")
    res2 = SimpleNamespace()
    q = np.tile(np.array([[0.4, 0.6]]), (5, 1))
    _stack_member_predictions([q, q], res2)
    assert res2.member_test_preds.shape == (5, 2)


def test_failed_candidate_is_not_suggested_again():
    """35-F6: a candidate whose evaluation was NaN is never re-suggested."""
    from mlframe.models._optimization_search import MBHOptimizer

    opt = MBHOptimizer(
        search_space=np.arange(30),
        model_name="ETR",
        init_num_samples=0,
        seeded_inputs=[5, 15],
        random_state=0,
        known_candidates=[0, 10, 20, 29],
        known_evaluations=[0.1, 0.5, 0.4, 0.2],
    )
    seen = []
    for _ in range(15):
        c = opt.suggest_candidate()
        if c is None or not isinstance(c, (int, np.integer)):
            break
        seen.append(int(c))
        opt.submit_evaluations([c], [float("nan")], [0.0])
    assert len(seen) == len(set(seen)) and len(seen) > 3
    assert set(seen) <= opt.failed_candidates


def test_enrich_numaggs_without_keep_probs():
    """35-F7: ``keep_probs=False`` with ``models_names`` builds only the numagg columns; a bad names length is a clear error."""
    from mlframe.models.ensembling.base import enrich_ensemble_preds_with_numaggs

    preds = np.random.default_rng(0).random((6, 2))
    out = enrich_ensemble_preds_with_numaggs(preds, models_names=["a", "b"], keep_probs=False, means_only=True)
    assert "a" not in out.columns and len(out) == 6
    with pytest.raises(ValueError):
        enrich_ensemble_preds_with_numaggs(preds, models_names=["a"], keep_probs=True, means_only=True)


def test_outlier_gate_with_all_nan_member_still_flags_outlier():
    """35-F8: an all-NaN member must not turn the relative thresholds NaN and disable the gate for the others."""
    from mlframe.models.ensembling.predict import _compute_outlier_gate

    rng = np.random.default_rng(0)
    base = rng.random((50, 1))
    good = [base + rng.normal(0, 0.01, base.shape) for _ in range(3)]
    bad = base + 5.0
    nan_member = np.full_like(base, np.nan)
    preds = [*good, bad, nan_member]
    arr = np.stack(preds)
    skipped, _, _, rel_mae, _, _, _ = _compute_outlier_gate(preds, arr, 0.0, 0.0, 3.0, 0.0)
    assert np.isfinite(rel_mae)
    assert 3 in skipped


def test_diversity_drop_removes_one_of_two_duplicate_tags():
    """35-F9: two members sharing a tag are dropped by position, so exactly one goes and the other survives."""
    from mlframe.models.ensembling._correlation import compute_high_correlation_pairs
    from mlframe.models.ensembling.score_flavours import apply_diversity_drop

    rng = np.random.default_rng(0)
    v = rng.random(40)
    members = [SimpleNamespace(val_preds=v), SimpleNamespace(val_preds=v + 1e-4 * rng.random(40)), SimpleNamespace(val_preds=rng.random(40))]
    tags = ["cb", "cb", "lgb"]
    pairs, split = compute_high_correlation_pairs(members, tags, threshold=0.9)
    assert pairs
    res: dict = {}
    kept, ktags, _, dropped = apply_diversity_drop(list(members), list(tags), ["cb", "cb", "lgb"], pairs, {}, 0.95, 0.9, split, res)
    assert len(kept) == 2 and ktags.count("cb") == 1 and len(dropped) == 1


def test_streaming_ensemble_matches_materialised_on_nan_member():
    """35-F10: a NaN cell in one member falls back to the mean of the finite members, not NaN."""
    from mlframe.models.ensembling.predict import ensemble_probabilistic_predictions_streaming

    a = np.array([[0.2, 0.8], [0.4, 0.6]])
    b = np.array([[0.4, 0.6], [np.nan, 0.5]])
    out, _, _ = ensemble_probabilistic_predictions_streaming(a, b, ensemble_method="arithm", verbose=False)
    assert np.isfinite(out).all()
    assert float(out[1, 0]) == pytest.approx(0.4)
