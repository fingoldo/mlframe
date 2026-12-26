"""The one shared pass of the py_ci_shared gates that scan many Python files.

A test module registers a gate at import with ``handle = gates.add(gate, ...)`` and its test calls ``handle()``. The first handle called runs every
registered gate that a selected test uses, in step, so that each file is parsed once for all of them. ``conftest`` tells the pass which tests are selected.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

try:
    from py_ci_shared._core.lockstep import SharedPass
except ImportError:  # a py_ci_shared without lockstep: every handle runs its own gate, as before

    class SharedPass:  # type: ignore[no-redef]
        """Stand-in without sharing."""

        def add(self, call: Callable[..., Any], *args: Any, **kwargs: Any) -> Callable[[], Any]:
            """Return a function that runs the call by itself: an older py_ci_shared has no shared pass."""
            return lambda: call(*args, **kwargs)

        def keep_selected(self, items: Iterable[Any]) -> None:
            """Nothing to select without a shared pass."""
            pass


gates = SharedPass()
