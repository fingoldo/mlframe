"""Cluster 18 regression: blend weights are fitted for multiclass (N, K>2) members, and an unpoolable case says why (audit 2026-11-20, finding 18-F2)."""

import logging

import numpy as np

from mlframe.models.ensembling.score_flavours import run_stacking_aware_gate


def _gate(probs, y, **kw):
    """Run the stacking-aware gate over ``probs`` and return (weights returned for the blend, the recorded result dict)."""
    res: dict = {}
    out = run_stacking_aware_gate(
        enable_stacking_aware_gate=True,
        _gate_preds_for_check=probs,
        target_arr=y,
        level_models_and_predictions=[object() for _ in probs],
        _ensemble_member_tags=[f"m{i}" for i in range(len(probs))],
        stacking_gate_min_weight=0.0,
        use_nnls_weights=True,
        res=res,
        verbose=False,
        **kw,
    )
    return out, res


def test_multiclass_members_get_fitted_weights_favouring_the_informative_one():
    """A member whose probabilities track the label outweighs a random one, and the weights fit the (N, K) blend (18-F2)."""
    n, k = 600, 3
    rng = np.random.default_rng(0)
    y = rng.integers(0, k, size=n)
    good = np.full((n, k), 0.05)
    good[np.arange(n), y] = 0.9
    noise = rng.dirichlet(np.ones(k), size=n)
    weights, res = _gate([good, noise], y)
    assert weights is not None and weights.shape == (2,)
    assert weights[0] > weights[1]
    assert res["_stacking_gate"]["weights"]["m0"] > res["_stacking_gate"]["weights"]["m1"]


def test_class_count_that_does_not_match_the_target_is_reported(caplog):
    """Members with K columns but a target holding fewer classes cannot be pooled one-vs-rest: an explicit warning, no weights (18-F2)."""
    n, k = 60, 4
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=n)  # only two classes present, four probability columns
    probs = [rng.dirichlet(np.ones(k), size=n) for _ in range(2)]
    with caplog.at_level(logging.WARNING):
        weights, _ = _gate(probs, y)
    assert weights is None
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "multiclass" in messages and "not supported" in messages, messages
