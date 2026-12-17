"""A ``<name>__mixoff`` companion target predicts its source target (its predictions are put back on the source's y scale), so it pools with it."""

from __future__ import annotations

import numpy as np

from mlframe.training.core._predict_composite_routing import has_single_original_target, original_target_of


def _metadata() -> dict:
    """Suite metadata of one regression target ``y`` that grew a mix-offset companion."""
    return {"mix_offset_targets": {"regression": {"y__mixoff": {"source": "y", "beta": 0.5}}}}


def test_the_companion_maps_to_its_source():
    """The companion's original target is its source; an unrelated name stays itself."""
    assert original_target_of(_metadata(), "regression", "y__mixoff") == "y"
    assert original_target_of(_metadata(), "regression", "z__mixoff") == "z__mixoff"


def test_a_target_and_its_companion_are_one_original_target():
    """Members of ``y`` and ``y__mixoff`` form a single-target suite (the one whose ensemble_predictions went missing)."""
    preds = {("regression", "y"): [np.zeros(3)], ("regression", "y__mixoff"): [np.ones(3)]}
    assert has_single_original_target(preds, _metadata())
    assert not has_single_original_target({**preds, ("regression", "w"): [np.ones(3)]}, _metadata())
