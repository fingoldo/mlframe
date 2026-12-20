"""Typed numba containers built and filled inside disk-cached kernels.

``numba.typed.Dict.empty`` / ``List.empty_list`` / ``d[k] = v`` called from Python compile numba's own container methods in every new process, and that
compile is not disk-cacheable (about 5 s for the first unicode-keyed dict, about 3 s per typed-list type). The same operations inside an ``@njit(cache=True)``
function are linked into that function's object code, so the cache holds them and a later process loads them instead of compiling. The containers these helpers
return are ordinary typed ``Dict`` / ``List`` objects of the same numba types the kernels already take, so no kernel signature changes.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numba import njit, types
from numba.typed import Dict, List

# Intentional float64: the memo cache holds doubles
_ARRAY_F64_A = types.Array(types.float64, 1, "A")
_ARRAY_F32_A = types.Array(types.float32, 1, "A")
# Intentional float64: the memo cache holds doubles
_ARRAY_F64_C = types.Array(types.float64, 1, "C")
_ARRAY_F32_C = types.Array(types.float32, 1, "C")


@njit(cache=True)
def new_unicode_f64_dict() -> Any:
    """An empty typed ``Dict`` with ``str`` keys and double values (the memo-cache type of the information-theory kernels)."""
    # Intentional float64: the memo cache holds doubles
    return Dict.empty(key_type=types.unicode_type, value_type=types.float64)


@njit(cache=True)
def set_unicode_f64(cache: Any, key: str, value: float) -> None:
    """``cache[key] = value`` on a ``str -> double`` typed dict."""
    cache[key] = value


@njit(cache=True)
def new_f64_a_list() -> Any:
    """An empty typed list of 1-D double arrays of any layout."""
    return List.empty_list(_ARRAY_F64_A)


@njit(cache=True)
def new_f32_a_list() -> Any:
    """An empty typed list of 1-D float32 arrays of any layout."""
    return List.empty_list(_ARRAY_F32_A)


@njit(cache=True)
def new_f64_c_list() -> Any:
    """An empty typed list of C-contiguous 1-D double arrays."""
    return List.empty_list(_ARRAY_F64_C)


@njit(cache=True)
def new_f32_c_list() -> Any:
    """An empty typed list of C-contiguous 1-D float32 arrays."""
    return List.empty_list(_ARRAY_F32_C)


@njit(cache=True)
def append_array(items: Any, array: Any) -> None:
    """``items.append(array)`` on a typed list of 1-D arrays."""
    items.append(array)


# Python-side reads and bulk copies of the ``str -> float64`` caches. Each Python-side method call on a typed dict (``len``, ``in``, ``[]``, ``.get``, iteration) compiles numba's own method
# implementation in every new process; the kernels below do the same work inside cached functions. Keys cross the boundary as one string joined by ``_KEY_SEP`` and one float64 array.
_KEY_SEP = "\x00"


@njit(cache=True)
def unicode_f64_len(cache: Any) -> int:
    """``len(cache)`` of a ``str -> double`` typed dict."""
    return len(cache)


@njit(cache=True)
def unicode_f64_contains(cache: Any, key: str) -> bool:
    """``key in cache`` of a ``str -> double`` typed dict."""
    return key in cache


@njit(cache=True)
def unicode_f64_lookup(cache: Any, key: str, default: float) -> float:
    """``cache.get(key, default)`` of a ``str -> double`` typed dict."""
    return cache.get(key, default)  # type: ignore[no-any-return]  # the typed dict is an untyped numba container to mypy


@njit(cache=True)
def _dump_unicode_f64(cache: Any, sep: str) -> Any:
    """The keys of ``cache`` joined by ``sep`` and the matching values, in the dict's iteration order."""
    keys = List.empty_list(types.unicode_type)
    values = np.empty(len(cache), dtype=np.float64)  # Intentional float64: the values of a float64 dict
    i = 0
    for k in cache:
        keys.append(k)
        values[i] = cache[k]
        i += 1
    return sep.join(keys), values


@njit(cache=True)
def _fill_unicode_f64(cache: Any, joined: str, sep: str, values: Any) -> None:
    """``cache[key_i] = values[i]`` for the keys joined in ``joined``."""
    keys = joined.split(sep)
    for i in range(values.shape[0]):
        cache[keys[i]] = values[i]


def is_unicode_f64_dict(obj: Any) -> bool:
    """True for a numba typed dict (any other mapping, a plain ``dict``, is read with the Python operations)."""
    return isinstance(obj, Dict)


def typed_len(cache: Any) -> int:
    """``len(cache)`` of a plain mapping or a ``str -> double`` typed dict, without compiling numba's ``len`` method."""
    return int(unicode_f64_len(cache)) if is_unicode_f64_dict(cache) else len(cache)


def typed_set(cache: Any, key: str, value: float) -> None:
    """``cache[key] = value`` of a plain mapping or a typed dict."""
    if is_unicode_f64_dict(cache):
        set_unicode_f64(cache, key, value)
    else:
        cache[key] = value


def typed_set_many(cache: Any, keys: "list[str]", values: Any) -> None:
    """``cache[keys[i]] = float(values[i])`` for every key, in one call on a typed dict (one crossing into the cached kernel instead of one per key: the conditional-MI prefill wrote
    10000 keys a selected variable). The keys must not contain ``_KEY_SEP``."""
    vals = np.asarray(values, dtype=np.float64)  # Intentional float64: the values of a float64 dict, widened as ``float()`` widens each
    if not is_unicode_f64_dict(cache):
        for k, v in zip(keys, vals.tolist()):
            cache[k] = v
        return
    if keys:
        _fill_unicode_f64(cache, _KEY_SEP.join(keys), _KEY_SEP, np.ascontiguousarray(vals[: len(keys)]))


def typed_contains(cache: Any, key: str) -> bool:
    """``key in cache`` of a plain mapping or a typed dict."""
    return bool(unicode_f64_contains(cache, key)) if is_unicode_f64_dict(cache) else key in cache


def typed_get(cache: Any, key: str, default: Optional[float] = None) -> Optional[float]:
    """``cache.get(key, default)`` of a plain mapping or a typed dict (``default`` may be ``None``)."""
    if not is_unicode_f64_dict(cache):
        found = cache.get(key, default)
        return None if found is None else float(found)
    if not unicode_f64_contains(cache, key):
        return default
    return float(unicode_f64_lookup(cache, key, 0.0))


def typed_items(cache: Any) -> "list[tuple[str, float]]":
    """``list(cache.items())`` of a plain mapping or a ``str -> double`` typed dict, in the dict's own order."""
    if not is_unicode_f64_dict(cache):
        return list(cache.items())
    n = int(unicode_f64_len(cache))
    if not n:
        return []
    joined, values = _dump_unicode_f64(cache, _KEY_SEP)
    keys = joined.split(_KEY_SEP)
    if len(keys) != n:  # a key holds the separator: read the dict key by key
        return [(k, float(unicode_f64_lookup(cache, k, 0.0))) for k in cache]
    return list(zip(keys, values.tolist()))


def typed_to_dict(cache: Any) -> dict:
    """``dict(cache)`` of a plain mapping or a ``str -> double`` typed dict."""
    return dict(typed_items(cache)) if is_unicode_f64_dict(cache) else dict(cache)


def typed_keys(cache: Any) -> "list[str]":
    """``list(cache.keys())`` of a plain mapping or a typed dict."""
    return [k for k, _v in typed_items(cache)] if is_unicode_f64_dict(cache) else list(cache.keys())


def typed_dict_from(mapping: Optional[Any]) -> Any:
    """A new ``str -> double`` typed dict holding the items of ``mapping`` (``None`` or empty: an empty one); built and filled inside cached kernels."""
    cache = new_unicode_f64_dict()
    if not mapping:
        return cache
    keys = list(mapping.keys())
    joined = _KEY_SEP.join(keys)
    if joined.count(_KEY_SEP) != len(keys) - 1:  # a key holds the separator: one cached insert per key
        for k in keys:
            set_unicode_f64(cache, k, float(mapping[k]))
        return cache
    # Intentional float64: the memo cache holds doubles
    _fill_unicode_f64(cache, joined, _KEY_SEP, np.fromiter((mapping[k] for k in keys), dtype=np.float64, count=len(keys)))
    return cache
