"""Wave-3 wire-in: ``feature_handling_apply`` must be invoked by ``_train_one_target`` when ``ctx.feature_handling_config`` is set.

Before this wave, the ``feature_handling_config`` kwarg was accepted by ``train_mlframe_models_suite`` and validated in
``setup_configuration``, but the per-target training loop never actually called ``feature_handling_apply`` -- the kwarg was dead. These
tests pin the wire-in: a no-op default path when fhc is None, an active path when fhc is supplied, and the assembled result lands on
``ctx.artifacts["feature_handling_fitted"]`` so a future predict-side wave can replay handlers.

The tests target the small helper ``_maybe_run_feature_handling_apply`` directly with a hand-built ctx + frames; exercising the full
``_train_one_target`` (which pulls in ~50 ctx attributes, OD filtering, strategies, model loops) would be a fixture nightmare for a wire-
in check. The helper is the wire seam, so testing it surfaces the same regression.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import numpy as np
import polars as pl
import pytest

from mlframe.training.core._phase_train_one_target import _maybe_run_feature_handling_apply


def _make_synth_frames(n: int = 64):
    """Make synth frames."""
    rng = np.random.RandomState(0)
    text_choices = [
        "great product fast shipping recommended",
        "terrible quality waste of money",
        "mid quality acceptable for the price",
        "amazing value highly recommended",
        "poor build quality returned it",
    ]
    df = pl.DataFrame(
        {
            "review": [text_choices[i % len(text_choices)] for i in range(n)],
            "x_num": rng.randn(n).astype(np.float32),
        }
    )
    return df


def _make_ctx(*, fhc, sorted_models=("xgb",)):
    """Minimal SimpleNamespace ctx -- _maybe_run_feature_handling_apply only reads a handful of attrs.

    Real TrainingContext uses slots=True so an ad-hoc test fixture cannot add a runtime attribute on it; SimpleNamespace lets the test
    poke arbitrary attrs without depending on the dataclass schema.
    """
    return SimpleNamespace(
        feature_handling_config=fhc,
        sorted_mlframe_models=list(sorted_models),
        mlframe_models=list(sorted_models),
        artifacts={},
    )


# =====================================================================
# (a) Default-off: fhc=None -> no call, no artifact written
# =====================================================================


def test_default_off_no_apply_call(monkeypatch):
    """Default off no apply call."""
    train_df = _make_synth_frames()
    target = np.zeros(len(train_df), dtype=np.int32)
    ctx = _make_ctx(fhc=None)

    apply_mock = mock.Mock()
    monkeypatch.setattr(
        "mlframe.training.feature_handling.feature_handling_apply",
        apply_mock,
    )

    result = _maybe_run_feature_handling_apply(
        ctx,
        cur_target_name="t1",
        train_df=train_df,
        val_df=None,
        test_df=None,
        current_train_target=target,
    )
    assert result is None
    apply_mock.assert_not_called()
    assert "feature_handling_fitted" not in ctx.artifacts


# =====================================================================
# (b) Wired-on: fhc set -> apply IS called, result lands in ctx.artifacts
# =====================================================================


def test_wired_on_apply_invoked_and_stashed():
    """Wired on apply invoked and stashed."""
    from mlframe.training.feature_handling import tfidf_only

    train_df = _make_synth_frames()
    val_df = _make_synth_frames(n=32)
    test_df = _make_synth_frames(n=16)
    target = np.random.RandomState(1).randint(0, 2, size=len(train_df)).astype(np.int32)
    fhc = tfidf_only(max_features=8)
    ctx = _make_ctx(fhc=fhc, sorted_models=("xgb",))

    result = _maybe_run_feature_handling_apply(
        ctx,
        cur_target_name="t1",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        current_train_target=target,
    )
    assert result is not None
    # FeatureHandlingResult carries an assembled train block.
    assert result.train is not None
    # And it landed on ctx.artifacts at the expected nesting.
    fitted = ctx.artifacts.get("feature_handling_fitted")
    assert fitted is not None
    assert "t1" in fitted
    assert fitted["t1"] is result


def test_wired_on_passes_frames_and_target_to_apply(monkeypatch):
    """The wire-in must forward train/val/test frames + train_target + fhc + a model_kind to feature_handling_apply.

    Asserts the call kwargs by mocking the apply target inside the module's local import binding.
    """
    from mlframe.training.feature_handling import tfidf_only

    train_df = _make_synth_frames()
    val_df = _make_synth_frames(n=32)
    test_df = _make_synth_frames(n=16)
    target = np.zeros(len(train_df), dtype=np.int32)
    fhc = tfidf_only(max_features=4)
    ctx = _make_ctx(fhc=fhc, sorted_models=("cb",))

    apply_mock = mock.Mock(return_value=SimpleNamespace(train=object(), val=None, test=None, feature_names=[]))
    # The helper does ``from mlframe.training.feature_handling import feature_handling_apply`` inside its body, so the patch must hit
    # the canonical module attribute that gets re-bound on import.
    monkeypatch.setattr(
        "mlframe.training.feature_handling.feature_handling_apply",
        apply_mock,
    )

    _maybe_run_feature_handling_apply(
        ctx,
        cur_target_name="tA",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        current_train_target=target,
    )
    apply_mock.assert_called_once()
    _, kwargs = apply_mock.call_args
    assert kwargs["train_df"] is train_df
    assert kwargs["val_df"] is val_df
    assert kwargs["test_df"] is test_df
    assert kwargs["train_target"] is target
    assert kwargs["fhc"] is fhc
    assert kwargs["model_kind"] == "cb"


# =====================================================================
# (c) sample_weight: accepted by the helper signature (forward-compat)
# =====================================================================


def test_sample_weight_kwarg_accepted_today():
    """The helper accepts ``sample_weight`` and threads it through to ``feature_handling_apply``
    (TRAINING_FEATURE_HANDLING_TARGETS-2). With a text-only FHC (no target-encoder handlers) the weight
    is simply unused by any handler in the chain, so this just confirms the call still succeeds.
    """
    from mlframe.training.feature_handling import tfidf_only

    train_df = _make_synth_frames()
    target = np.zeros(len(train_df), dtype=np.int32)
    fhc = tfidf_only(max_features=4)
    ctx = _make_ctx(fhc=fhc)

    sw = np.linspace(0.5, 1.5, len(train_df), dtype=np.float32)
    # Must not raise.
    result = _maybe_run_feature_handling_apply(
        ctx,
        cur_target_name="t1",
        train_df=train_df,
        val_df=None,
        test_df=None,
        current_train_target=target,
        sample_weight=sw,
    )
    assert result.val is None and result.test is None
    assert len(result.feature_names) >= 1


# =====================================================================
# Edge: malformed config -> ValueError re-raised with named kwarg
# =====================================================================


def test_malformed_config_reraises_with_clear_kwarg_name(monkeypatch):
    """``feature_handling_apply`` raising ``ValueError`` on validate_against_models must be re-raised mentioning ``feature_handling_config``.

    Users greping ``feature_handling_config`` in the traceback should hit the wrapper, not the deep validator.
    """
    train_df = _make_synth_frames()
    target = np.zeros(len(train_df), dtype=np.int32)
    fhc = mock.Mock()  # any non-None
    ctx = _make_ctx(fhc=fhc, sorted_models=("xgb",))

    def _raise(**_kw):
        """Raise."""
        raise ValueError("synthetic: handler chain incompatible with xgb")

    monkeypatch.setattr(
        "mlframe.training.feature_handling.feature_handling_apply",
        _raise,
    )

    with pytest.raises(ValueError, match="feature_handling_config"):
        _maybe_run_feature_handling_apply(
            ctx,
            cur_target_name="t1",
            train_df=train_df,
            val_df=None,
            test_df=None,
            current_train_target=target,
        )


# =====================================================================
# Edge: helper exists at the expected import path (regression guard)
# =====================================================================


def test_helper_is_module_level_in_phase_train_one_target():
    """If a future refactor moves the helper, this fast-failing test surfaces the breakage before the wire-in goes dark."""
    from mlframe.training.core import _phase_train_one_target as pt

    assert hasattr(pt, "_maybe_run_feature_handling_apply"), (
        "_maybe_run_feature_handling_apply must remain a module-level symbol of _phase_train_one_target; the test rig + future "
        "predict-side wave both import it from there."
    )


def test_train_one_target_actually_calls_the_helper(monkeypatch):
    """The per-target model-setup phase invokes ``_maybe_run_feature_handling_apply`` with the target's frames, its training target and the sample weights.

    The helper is replaced by a recorder that halts the phase right after the call, so the test needs only the ctx attributes read up to that seam.
    If the call is dropped the phase runs on past the seam and never reaches the recorder.
    """
    from mlframe.training.core import _phase_train_one_target as parent
    from mlframe.training.core import _phase_train_one_target_model_setup as setup_mod

    class _Reached(Exception):
        """Raised by the recorder to stop the phase once the wire-in call was made."""

    calls: list = []

    def _recorder(*args, **kwargs):
        """Record the call and halt the phase."""
        calls.append((args, kwargs))
        raise _Reached

    monkeypatch.setattr(parent, "_maybe_run_feature_handling_apply", _recorder)
    monkeypatch.setattr(setup_mod, "_setup_model_directories", lambda **_kw: ("plot_file", "model_file"))

    ctx = mock.MagicMock()
    ctx.mlframe_models = ["xgb"]
    ctx.filtered_train_idx = np.arange(5)
    ctx.filtered_val_idx = None
    ctx.test_idx = None
    ctx.train_df_polars = None
    ctx.val_df_polars = None
    ctx.test_df_polars = None
    ctx.filtered_train_df = "train-frame"
    ctx.filtered_val_df = "val-frame"
    ctx.test_df_pd = "test-frame"
    ctx.calib_idx = None
    ctx.calib_df = None
    sample_weights = np.linspace(0.5, 1.5, 10)
    # ``ctx.sample_weights`` is ``{weight schema: weights}``; the helper takes the first non-uniform schema, sliced to the train rows.
    ctx.sample_weights = {"uniform": None, "recency": sample_weights}
    target = np.arange(10, dtype=np.float64) * 2.0

    with pytest.raises(_Reached):
        setup_mod._setup_per_target_mlframe_models(
            ctx=ctx, target_type="regression", cur_target_name="t1", cur_target_values=target, metadata={}, slug_to_original_target_name={}
        )
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (ctx,)
    assert kwargs["cur_target_name"] == "t1"
    assert (kwargs["train_df"], kwargs["val_df"], kwargs["test_df"]) == ("train-frame", "val-frame", "test-frame")
    assert np.array_equal(kwargs["current_train_target"], target[:5])
    assert np.array_equal(kwargs["sample_weight"], sample_weights[:5])
