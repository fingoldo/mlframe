"""No kernel of the polynomial optimizer is compiled with the full fastmath set, which assumes no NaN or inf exists."""

from __future__ import annotations

import ast
import inspect
import re

from numba import config as numba_config
from numba.core.registry import CPUDispatcher

from mlframe.feature_selection.filters import _numba_polynom_optimizer as mod


def test_no_dispatcher_uses_full_fastmath():
    """The full ``fastmath=True`` set carries nnan / ninf; every kernel must compile with an explicit NaN-safe flag set (or none)."""
    dispatchers = {name: obj for name, obj in vars(mod).items() if isinstance(obj, CPUDispatcher) and obj.py_func.__module__ == mod.__name__}
    if numba_config.DISABLE_JIT:
        # Under NUMBA_DISABLE_JIT the decorator returns plain functions (no CPUDispatcher, no targetoptions), so the
        # decorator arguments are read from the module source instead: every ``@njit(...)`` line is checked.
        decorators = re.findall(r"^@njit\((.*)\)\s*$", inspect.getsource(mod), flags=re.MULTILINE)
        assert len(decorators) >= 10, f"expected >= 10 njit kernels in the module source, found {len(decorators)}"
        for d in decorators:
            m = re.search(r"fastmath\s*=\s*([^,)]+)", d)
            if m is None:
                continue
            text = m.group(1).strip()
            try:
                value = ast.literal_eval(text)  # the literal the decorator spells out
            except (ValueError, SyntaxError):
                value = vars(mod)[text]  # or the module constant it names
            assert value is not True, f"compiled with full fastmath: {d}"
            if isinstance(value, (set, frozenset)):
                assert not {"nnan", "ninf"} & set(value), d
        return
    assert len(dispatchers) >= 10
    offenders = [name for name, d in dispatchers.items() if d.targetoptions.get("fastmath") is True]
    assert not offenders, f"compiled with full fastmath: {offenders}"
    for name, d in dispatchers.items():
        flags = d.targetoptions.get("fastmath")
        if isinstance(flags, (set, frozenset)):
            assert not {"nnan", "ninf"} & set(flags), name
