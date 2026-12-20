"""Round budget for OOF fold models: stop where the deployed model stopped instead of running every configured round."""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_ROUND_PARAMS = ("iterations", "n_estimators")


def deployed_round_budget(model: Any) -> Optional[int]:
    """Number of boosting rounds the already-fit ``model`` kept after early stopping, or ``None`` when unknown.

    Reads LightGBM ``best_iteration_`` (1-based), XGBoost ``best_iteration`` (0-based) and CatBoost ``get_best_iteration()`` (0-based).
    A best round of ``None``/0 on a LightGBM model means early stopping never fired, which is not a budget.
    """
    inner = getattr(model, "steps", None)
    if inner:
        model = inner[-1][1]
    inner_reg = getattr(model, "regressor_", None)
    if inner_reg is not None:
        model = inner_reg
    getter = getattr(model, "get_best_iteration", None)
    if callable(getter):
        # CatBoost also exposes ``best_iteration_`` but 0-based, so it must be handled before the 1-based LightGBM attribute.
        try:
            cb_best = getter()
        except Exception as exc:
            # fallback: estimators without a usable get_best_iteration have no best round, so the budget stays unset.
            logger.debug("get_best_iteration unavailable on %s: %r", type(model).__name__, exc)
            return None
        if isinstance(cb_best, int) and not isinstance(cb_best, bool) and cb_best >= 0:
            return int(cb_best) + 1
        return None
    best = getattr(model, "best_iteration_", None)
    if isinstance(best, int) and not isinstance(best, bool) and best > 0:
        return int(best)
    best = getattr(model, "best_iteration", None)
    if isinstance(best, int) and not isinstance(best, bool) and best >= 0 and hasattr(model, "get_booster"):
        return int(best) + 1
    return None


def apply_round_budget(estimator: Any, rounds: Optional[int]) -> Optional[str]:
    """Set the round-count hyperparameter of the unfitted OOF clone to ``rounds``; return the parameter name set, else ``None``."""
    if rounds is None or rounds <= 0:
        return None
    try:
        params = estimator.get_params(deep=False)
    except (AttributeError, TypeError) as _exc:
        logger.warning("apply_round_budget fell back to its default after %s", type(_exc).__name__)
        return None
    for name in _ROUND_PARAMS:
        if name in params:
            try:
                estimator.set_params(**{name: int(rounds)})
            except (ValueError, TypeError) as _exc:
                logger.warning("apply_round_budget fell back to its default after %s", type(_exc).__name__)
                return None
            return name
    return None
