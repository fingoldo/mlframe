"""The three-member baseline ensemble is fitted by ONE shared helper; its logistic-failure fallback is a throttled WARNING and every copy uses it."""

import logging

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from mlframe.feature_engineering.transformer import _baseline_oof as bo
from mlframe.feature_engineering.transformer import fisher_weighted_residual as fwr
from mlframe.feature_engineering.transformer import gradient_direction_agreement as gda


def _binary_data() -> tuple:
    """A small separable binary problem."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3)).astype(np.float32)
    return X, (X[:, 0] + 0.1 * rng.normal(size=80) > 0).astype(np.float32)


def _break_logistic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every LogisticRegression fit raise."""

    class _Boom:
        """LogisticRegression stand-in whose constructor fails."""

        def __init__(self, *args, **kwargs) -> None:
            """Always fail, like a solver that cannot converge."""
            raise RuntimeError("no convergence")

    monkeypatch.setattr("sklearn.linear_model.LogisticRegression", _Boom)


def test_logistic_failure_warns_throttled_and_returns_none_member(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A failed logistic member comes back as None, logs at WARNING, and the warning stops repeating after the throttle count."""
    _break_logistic(monkeypatch)
    X, y = _binary_data()
    owner = "mlframe.test_owner_throttle_probe"
    with caplog.at_level(logging.WARNING, logger=owner):
        for _ in range(9):
            m1, m2, m3, is_binary = bo.fit_three_members(X, y, "binary", 0, owner=owner)
    assert m3 is None and is_binary and m1 is not m2
    warned = [r for r in caplog.records if r.name == owner and r.levelno == logging.WARNING]
    assert 1 <= len(warned) < 9


def test_three_member_predictions_fall_back_to_prior_for_failed_member(monkeypatch: pytest.MonkeyPatch) -> None:
    """The prediction wrapper fills the failed member's column with the class prior."""
    _break_logistic(monkeypatch)
    X, y = _binary_data()
    out = bo.three_member_predictions(X, y, X[:5], "binary", 0, owner="mlframe.test_owner_prior_probe")
    np.testing.assert_allclose(out[:, 2], float(y.mean()), rtol=1e-6)
    assert out.shape == (5, 3)


def test_gradient_direction_agreement_uses_the_shared_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """gradient_direction_agreement._fit_3baselines delegates to bo.fit_three_members (no private model copy)."""
    calls = []
    real = gda.fit_three_members

    def _spy(*args, **kwargs):
        """Record the call and forward it."""
        calls.append(kwargs.get("owner"))
        return real(*args, **kwargs)

    monkeypatch.setattr(gda, "fit_three_members", _spy)
    X, y = _binary_data()
    m1, m2, m3, is_binary = gda._fit_3baselines(X, y, "binary", 1)
    assert calls == [gda.__name__] and is_binary and m3 is not None and m1 is not None and m2 is not None


def test_fisher_oof_predictions_use_the_shared_shallow_member(monkeypatch: pytest.MonkeyPatch) -> None:
    """fisher_weighted_residual._oof_train_predictions fits its model through bo.fit_shallow_member."""
    seen = []
    real = bo.fit_shallow_member

    def _spy(*args, **kwargs):
        """Record the call and forward it."""
        seen.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(bo, "fit_shallow_member", _spy)
    X, y = _binary_data()
    preds = fwr._oof_train_predictions(X, y, True, 0)
    assert len(seen) == 3 and all(flag is True for flag in seen)
    assert preds.shape == (80,) and np.all((preds >= 0) & (preds <= 1))
