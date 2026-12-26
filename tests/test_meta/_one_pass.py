"""Whether a tree parsed now is about to be dropped.

The shared pass (``_gates_pass``) runs each check inside :func:`keeping_no_trees`, and the module caches of ``_shared_ast_cache`` keep nothing
of a tree while :func:`in_pass` is true, so that one tree is held at a time.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

_active = 0


def in_pass() -> bool:
    """True while the pass is running its checks: a tree parsed now is to be dropped with its file, so no cache may keep it."""
    return _active > 0


@contextmanager
def keeping_no_trees() -> Iterator[None]:
    """While active :func:`in_pass` is true, so the module caches keep nothing of a tree that is about to be dropped."""
    global _active
    _active += 1
    try:
        yield
    finally:
        _active -= 1
