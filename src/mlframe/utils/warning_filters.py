"""Warning suppression that is safe to use from worker threads.

``warnings.catch_warnings()`` snapshots and restores a PROCESS-GLOBAL filter list. Two joblib ``backend="threading"``
workers running the same block overlap: one thread's ``__exit__`` restores the snapshot it took before the other
entered, so the other's suppression disappears mid-computation (warning spam), or an "ignore" leaks past its block and
hides a genuine warning - a numpy ``RuntimeWarning`` over a silent NaN - in unrelated caller code.

The filters here are installed ONCE and never removed, so nothing races a restore. That is only acceptable because each
one is narrow: a specific message, or a category plus the module it may be silenced for. A blanket "ignore this whole
category" must not be installed this way; for numpy's own floating-point warnings use ``np.errstate``, which is
thread-local.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

_INSTALLED: set = set()
_LOCK = threading.Lock()


def _filter_present(action: str, message: str, category: type, module: str) -> bool:
    """True when ``warnings.filters`` still holds this exact filter (a ``catch_warnings`` exit or ``resetwarnings`` removes it) (53-F9)."""
    for act, msg_re, cat, mod_re, _lineno in warnings.filters:
        if act == action and cat is category and (msg_re.pattern if msg_re is not None else "") == message and (mod_re.pattern if mod_re is not None else "") == module:
            return True
    return False


def install_filter_once(action: Literal["default", "error", "ignore", "always", "all", "module", "once"] = "ignore", *, message: str = "", category: type = Warning, module: str = "") -> bool:
    """Install one narrow warning filter, at most once per process; True when this call installed it.

    ``message`` and ``module`` are regexes matched as ``warnings.filterwarnings`` matches them.
    """
    key = (action, message, category, module)
    with _LOCK:
        if key in _INSTALLED and _filter_present(action, message, category, module):
            return False
        warnings.filterwarnings(action, message=message, category=category, module=module)
        _INSTALLED.add(key)
        return True


@contextmanager
def silenced_once(category: type, module: str) -> Iterator[None]:
    """Block-shaped spelling of ``install_filter_once(category=..., module=...)``: installs the narrow filter once, never restores it.

    Replaces ``warnings.catch_warnings()`` in code that runs on pool threads, where snapshot/restore of the global filter list races."""
    install_filter_once(category=category, module=module)
    yield
