"""A memo of device statistics of the operands of one call, for the length of that call, on its thread.

The basis routing sweep evaluates the SAME ``(n, K)`` operand block under eight bases, and each basis took the same statistics of it again: the column moments of the block (fourier, pade, rbf and the
centring of the four polynomial bases: seven passes), the centred block itself and its moments (four times), the nine decile centres of rbf and sigmoid (twice), and the heavy-tail verdict the
caller's cell build took again after the routing. Inside an ``operand_scope(M)`` each of those is computed once: a statistic is looked up by the identity of the array it is taken from, and only for
the arrays registered with the scope (the operand, and the blocks derived from it through :func:`register`), so a candidate matrix scored inside the scope is never kept alive by the memo. The scope
is per thread and ends with the outermost call; the stored arrays are read by the callers, never written.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator

_LOCAL = threading.local()


class _Scope:
    """The registered operands (``id -> array``, which also keeps each id from being reused while the scope lives) and the memoised values (``(kind, id) -> value``)."""

    __slots__ = ("operands", "values")

    def __init__(self, arrays: "tuple[Any, ...]"):
        self.operands = {id(a): a for a in arrays}
        self.values: dict = {}


@contextmanager
def operand_scope(*arrays: Any) -> Iterator[None]:
    """Memoise the statistics of ``arrays`` (and of what :func:`register` adds) taken on this thread until the block ends. Inside an enclosing scope the arrays join it, so a caller that routes a
    block and then builds the chosen cells of the same block (both inside its own scope) reuses the statistics the routing took; the values then live as long as the enclosing scope."""
    if getattr(_LOCAL, "scope", None) is not None:
        for a in arrays:
            register(a)
        yield
        return
    _LOCAL.scope = _Scope(arrays)
    try:
        yield
    finally:
        _LOCAL.scope = None


def register(array: Any) -> Any:
    """Add ``array`` (a block derived from a registered operand) to the active scope so its statistics are memoised too; returns ``array``. No-op outside a scope."""
    scope = getattr(_LOCAL, "scope", None)
    if scope is not None:
        scope.operands[id(array)] = array
    return array


def memoised(kind: Any, array: Any, compute: Callable[[], Any]) -> Any:
    """``compute()`` once per ``(kind, array)`` inside a scope that registered ``array``; a plain ``compute()`` otherwise. ``kind`` names the statistic and every argument that changes it."""
    scope = getattr(_LOCAL, "scope", None)
    if scope is None or scope.operands.get(id(array)) is not array:
        return compute()
    key = (kind, id(array))
    if key not in scope.values:
        scope.values[key] = compute()
    return scope.values[key]


__all__ = ["memoised", "operand_scope", "register"]
