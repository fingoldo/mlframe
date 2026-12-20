"""The ``fe_rejection_ledger_`` property of :class:`MRMR`, built on its first read (carved out of ``_mrmr_class`` for its size).

The fit keeps the raw rejection records; formatting half a million pair rows was 1.5 s at the end of a wide fit, for a frame most fits never read.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


class _MRMRRejectionLedgerMixin:
    """Supplies :attr:`fe_rejection_ledger_` (a data descriptor, so it wins over an instance attribute of the same name wherever it sits in the MRO)."""

    @property
    def fe_rejection_ledger_(self) -> "pd.DataFrame":
        """One row per FE candidate a gate rejected. The fit keeps the raw records; the frame is built on the first read and kept (formatting half a million rows was 1.5 s at the end of a wide
        fit). An assigned value (including an older pickle's frame) is returned as it is."""
        from .._fe_rejection_ledger import pending_rejection_ledger

        return pending_rejection_ledger(self)

    @fe_rejection_ledger_.setter
    def fe_rejection_ledger_(self, value: Any) -> None:
        """Stores ``value`` as the ledger; a pending build is dropped."""
        from .._fe_rejection_ledger import PENDING_LEDGER_KEY

        self.__dict__["fe_rejection_ledger_"] = value
        self.__dict__.pop(PENDING_LEDGER_KEY, None)

    @fe_rejection_ledger_.deleter
    def fe_rejection_ledger_(self) -> None:
        """Forgets both the ledger and a pending build."""
        from .._fe_rejection_ledger import PENDING_LEDGER_KEY

        self.__dict__.pop("fe_rejection_ledger_", None)
        self.__dict__.pop(PENDING_LEDGER_KEY, None)

    @property
    def fe_pair_rejection_counts_(self) -> "pd.DataFrame":
        """One row per ``(gate, reason, step)`` of the pair screen: ``rejected`` pairs and how many of them ``fe_rejection_ledger_`` ``listed`` (the nearest misses, at most
        ``fe_rejection_ledger_pair_rows``). Empty when the screen rejected nothing or listed every pair (``fe_rejection_ledger_pair_rows=None``)."""
        from .._fe_pair_rejection_sink import COUNTS_ATTR, pair_rejection_counts_frame

        if COUNTS_ATTR not in self.__dict__:
            raise AttributeError("fe_pair_rejection_counts_")
        return pair_rejection_counts_frame(self.__dict__[COUNTS_ATTR])
