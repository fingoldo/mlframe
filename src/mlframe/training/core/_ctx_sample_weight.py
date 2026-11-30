"""Resolve the sample weights a suite-level consumer (ensemble gate, recurrent rerun) should use from ``ctx.sample_weights``."""
from __future__ import annotations

from typing import Any, Optional


def resolve_ctx_sample_weight(ctx: Any) -> Optional[Any]:
    """Return the weights of the first non-uniform schema in ``ctx.sample_weights``, or None.

    ``ctx.sample_weights`` is ``{schema_name: weights}`` (e.g. ``{"uniform": None, "recency": arr}``), keyed by WEIGHT SCHEMA, not by
    target. Looking it up by target name (the pre-fix behaviour) always missed, so weighted suites ran unweighted ensembles. The
    uniform schema carries None; any schema with real weights wins, in dict order.
    """
    sw = getattr(ctx, "sample_weights", None)
    if not isinstance(sw, dict) or not sw:
        return None
    for name, values in sw.items():
        if name != "uniform" and values is not None:
            return values
    return None
