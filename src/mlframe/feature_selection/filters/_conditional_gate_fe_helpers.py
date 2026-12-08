"""Helpers carved out of ``_conditional_gate_fe`` to keep that module under its size budget."""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


# The gate-grid build kernels live in a sibling (file-size carve only); re-exported here because the parent
# is their only caller and `_conditional_gate_fe._gate_select_grid_njit` is the name benchmarks reference.
# Quantile grid for the tau scan: skip the extreme tails (a tau at q<=0.05 / q>=0.95 leaves one branch nearly empty, so the
# gate degenerates to a single column already on the raw list). 17 interior quantiles is enough to land near a true tau.
# The margins / prefixes / modes live in ``_conditional_gate_fe`` and ``_conditional_gate_naming`` (single source of truth).
_TAU_QUANTILES = tuple(np.round(np.linspace(0.1, 0.9, 17), 4))


def _scan_gate_column(gate_cols, arrs, operand_cols, _add):
    """Score the conditional-gate candidates for one gate column."""
    from mlframe.feature_selection.filters._fe_deadline import fe_deadline_passed, warn_deadline_truncation

    for _gi, cgate in enumerate(gate_cols):
        # Optional-enrichment wall-clock budget: stop the O(k_gate * k_operand^2) gate sweep once
        # MRMR.fit's deadline passes; flush whatever candidates are already queued and return the hits
        # found so far. No-op without a budget (mirrors the orth-univariate/pair-cross/extra-basis
        # generators' internal deadline check).
        if fe_deadline_passed():
            warn_deadline_truncation("conditional_gate", len(gate_cols) - _gi, len(gate_cols))
            break
        cv = arrs[cgate]
        taus = np.quantile(cv, _TAU_QUANTILES)
        others = [cn for cn in operand_cols if cn != cgate]
        # mask: one active column a (cols = (a, c)); baseline over {a, c}.
        for a in others:
            av = arrs[a]
            _add("mask", (a, cgate), (cv, av), taus, (a, cgate))
        # select: ordered (a, b), cols = (a, b, c); baseline over {a, b, c}.
        for a in others:
            for b in others:
                if a == b:
                    continue
                av, bv = arrs[a], arrs[b]
                _add("select", (a, b, cgate), (cv, av, bv), taus, (a, b, cgate))
