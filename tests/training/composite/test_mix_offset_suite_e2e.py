"""End-to-end: with ``mix_offset_enabled`` the suite trains a ``<target>__mixoff`` companion and records its feature-base mix."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")


def _frame(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """A frame whose target carries a strong linear term in a base column, plus a product of two noise-free columns."""
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=10.0, scale=3.0, size=n)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = 0.95 * base + 0.5 * x1 * x2 + rng.normal(scale=0.3, size=n)
    return pd.DataFrame({"TVT_prev": base, "x1": x1, "x2": x2, "target": y})


@pytest.fixture(scope="module")
def _mix_offset_run(tmp_path_factory):
    """Train the suite once with ``mix_offset_enabled``; the three tests below assert on the same run."""
    from mlframe.training.configs import CompositeTargetDiscoveryConfig
    from mlframe.training.core import train_mlframe_models_suite
    from tests.training.composite.test_composite_integration import _LEAN_OUTPUT_CONFIG_KWARGS, _LEAN_REPORTING_CONFIG_KWARGS, _build_minimal_fte

    data_dir = str(tmp_path_factory.mktemp("mix_offset_run") / "data")
    df = _frame()
    models, metadata = train_mlframe_models_suite(
        df=df,
        target_name="target",
        model_name="mix_offset_e2e",
        features_and_targets_extractor=_build_minimal_fte(),
        mlframe_models=["linear"],
        output_config={"data_dir": data_dir, "models_dir": "models", **_LEAN_OUTPUT_CONFIG_KWARGS},
        reporting_config=_LEAN_REPORTING_CONFIG_KWARGS,
        verbose=0,
        composite_target_discovery_config=CompositeTargetDiscoveryConfig(enabled=False, mix_offset_enabled=True),
    )
    return {"models": models, "metadata": metadata, "data_dir": data_dir, "df": df}


def test_mix_offset_companion_is_trained_and_recorded(_mix_offset_run):
    """The suite trains ``target__mixoff`` and writes its beta and source into metadata when the held-out gate accepts."""
    models, metadata = _mix_offset_run["models"], _mix_offset_run["metadata"]
    records = metadata.get("mix_offset_targets", {})
    assert records, "the gate should accept the strong linear base; no mix_offset_targets recorded"
    rec = next(iter(next(iter(records.values())).values()))
    assert rec["source"] == "target"
    # The gate's base is a sufficient-direction over the base column and the engineered row summaries, so its slope is on that
    # direction's own scale; the contract is that the base uses the raw base column and the recorded slope is finite.
    assert np.isfinite(rec["beta"])
    assert "TVT_prev" in rec["base"]  # the recorded base repr names its source column
    assert "target__mixoff" in str(models)


def test_companion_predictions_come_back_on_the_y_scale(_mix_offset_run):
    """Predicting through the suite returns the ``__mixoff`` model on the y scale: its RMSE against y is near the noise, not near the scale of y minus the base."""
    import glob
    import os

    from mlframe.training.core.predict import predict_mlframe_models_suite

    df = _mix_offset_run["df"]
    meta = glob.glob(os.path.join(_mix_offset_run["data_dir"], "**", "metadata.pkl.zst"), recursive=True)
    assert meta, "the suite saved no metadata"
    models_path = os.path.dirname(meta[0])
    X = df.drop(columns=["target"])
    y = df["target"].to_numpy(dtype=np.float64)
    result = predict_mlframe_models_suite(X, models_path, return_probabilities=False, verbose=0)
    keys = [k for k in result["predictions"] if "target__mixoff" in k]
    assert keys, f"no __mixoff prediction in {list(result['predictions'])}"
    y_pred = np.asarray(result["predictions"][keys[0]], dtype=np.float64)
    rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
    assert rmse < 1.0, f"companion RMSE against y is {rmse:.3f}; the offset was not added back (y scale is about {y.mean():.1f})"


def test_reloaded_metadata_keeps_the_recipe_and_beta(_mix_offset_run):
    """The metadata read back from disk carries the replayable recipe and the beta of the companion, so a reloaded suite can add the offset back."""
    import glob
    import os

    from mlframe.training.core._predict_main_suite import _load_suite_metadata

    meta_file = glob.glob(os.path.join(_mix_offset_run["data_dir"], "**", "metadata.pkl.zst"), recursive=True)
    assert meta_file
    models_path = os.path.dirname(meta_file[0])
    meta = _load_suite_metadata(models_path, None, 0)
    rec = next(iter(next(iter(meta["mix_offset_targets"].values())).values()))
    assert rec["recipe"] is not None
    assert np.isfinite(rec["beta"])
    assert "TVT_prev" in rec["base"]  # the recorded base repr names its source column
