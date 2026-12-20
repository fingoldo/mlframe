"""Effective value of an RFECV knob, honouring the auto-tune suggestion without writing it onto the estimator."""

from __future__ import annotations

from typing import Any


def effective_knob(est: Any, name: str, default: Any = None) -> Any:
    """Return the auto-tuned value of ``name`` when the last fit applied one, else the constructor value.

    The suggestion is kept in ``est._auto_tuned_`` so ``clone()`` and ``get_params()`` keep seeing the user's own settings.
    """
    tuned = getattr(est, "_auto_tuned_", None) or {}
    if name in tuned:
        return tuned[name]
    return getattr(est, name, default)
