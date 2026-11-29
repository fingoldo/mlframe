"""Content fingerprints for on-disk benchmark caches (audit 12-F57).

A cache key made of ``bed|seed|shape`` survives a changed generator or a changed selector, so stale selections
loaded silently. :func:`cache_fingerprint` hashes the actual data values and the source of the code that produced
the cached object, so any change to either gives a different key.
"""
from __future__ import annotations

import hashlib
import inspect
from typing import Any, Iterable

import numpy as np
import pandas as pd


def _update_with(h: Any, obj: Any) -> None:
    """Feed one data object (frame, series, array or scalar) into hash ``h`` by value."""
    if isinstance(obj, pd.DataFrame):
        h.update("|".join(map(str, obj.columns)).encode())
        h.update(np.ascontiguousarray(pd.util.hash_pandas_object(obj, index=False).to_numpy()).tobytes())
    elif isinstance(obj, pd.Series):
        h.update(np.ascontiguousarray(pd.util.hash_pandas_object(obj, index=False).to_numpy()).tobytes())
    elif isinstance(obj, np.ndarray):
        h.update(str(obj.shape).encode() + str(obj.dtype).encode())
        h.update(np.ascontiguousarray(obj).tobytes() if obj.dtype != object else repr(obj.tolist()).encode())
    else:
        h.update(repr(obj).encode())


def cache_fingerprint(data: Iterable[Any], code: Iterable[Any] = ()) -> str:
    """Return a 16-hex-char digest over the values of ``data`` and the source text of every object in ``code``."""
    h = hashlib.sha256()
    for obj in data:
        _update_with(h, obj)
    for fn in code:
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:16]
