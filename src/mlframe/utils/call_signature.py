"""What a callable accepts, read from its signature.

A call that is retried without an argument after ``except TypeError`` cannot tell "no such parameter" from a ``TypeError`` raised deep inside a callee that has it,
and then silently drops the argument. Ask here before the call instead.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

__all__ = ["callable_accepts_param", "fit_takes_target"]


def callable_accepts_param(fn: Callable[..., Any], name: str) -> bool:
    """True when ``fn`` declares a parameter ``name`` or accepts ``**kwargs``; a callable without a readable signature is assumed to accept it."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError) as exc:  # best-effort: a builtin says nothing; dropping the argument would be silent, a wrong one raises in the call
        logger.debug("signature of %r could not be read (%s); assuming it accepts %r", fn, type(exc).__name__, name)
        return True
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def fit_takes_target(estimator: Any) -> bool:
    """Whether ``estimator.fit`` can be called as ``fit(X, y)``; one without a readable signature is assumed to follow that sklearn convention."""
    try:
        signature = inspect.signature(estimator.fit)
    except (TypeError, ValueError) as exc:  # best-effort: a builtin says nothing; ``fit(X, y)`` is the convention and a wrong call raises
        logger.debug("fit signature of %s could not be read (%s); assuming fit(X, y)", type(estimator).__name__, type(exc).__name__)
        return True
    try:
        signature.bind(None, None)
    except TypeError:  # fail-closed: this is the answer, the fit does not take two positional arguments
        return False
    return True
