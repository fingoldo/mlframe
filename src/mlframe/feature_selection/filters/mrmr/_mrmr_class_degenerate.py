"""The ``degenerate_columns_`` property of :class:`MRMR` (carved out of ``_mrmr_class`` for its size): it waits for the audit's collinearity pass when that still runs beside the fit."""

from __future__ import annotations

from typing import Any


class _MRMRDegenerateAuditMixin:
    """Supplies :attr:`degenerate_columns_` (a data descriptor, so it wins over an instance attribute of the same name wherever it sits in the MRO)."""

    @property
    def degenerate_columns_(self) -> dict:
        """``{column: reason}`` of the degenerate-column audit (see ``_mrmr_degenerate``). A collinearity pass still running beside the fit is waited for and merged on this read."""
        from .._mrmr_degenerate import resolve_degenerate_columns

        return resolve_degenerate_columns(self)

    @degenerate_columns_.setter
    def degenerate_columns_(self, value: Any) -> None:
        """Stores ``value`` as the audit's verdicts; a pending collinearity pass is dropped (its thread ends on its own and nothing reads its result)."""
        from .._mrmr_degenerate import PENDING_DEGENERATE_KEY

        self.__dict__["degenerate_columns_"] = value
        self.__dict__.pop(PENDING_DEGENERATE_KEY, None)

    @degenerate_columns_.deleter
    def degenerate_columns_(self) -> None:
        """Forgets the verdicts and a pending pass."""
        from .._mrmr_degenerate import PENDING_DEGENERATE_KEY

        self.__dict__.pop("degenerate_columns_", None)
        self.__dict__.pop(PENDING_DEGENERATE_KEY, None)
