"""Typed numba containers built and filled inside disk-cached kernels.

``numba.typed.Dict.empty`` / ``List.empty_list`` / ``d[k] = v`` called from Python compile numba's own container methods in every new process, and that
compile is not disk-cacheable (about 5 s for the first unicode-keyed dict, about 3 s per typed-list type). The same operations inside an ``@njit(cache=True)``
function are linked into that function's object code, so the cache holds them and a later process loads them instead of compiling. The containers these helpers
return are ordinary typed ``Dict`` / ``List`` objects of the same numba types the kernels already take, so no kernel signature changes.
"""

from __future__ import annotations

from numba import njit, types
from numba.typed import Dict, List

_ARRAY_F64_A = types.Array(types.float64, 1, "A")
_ARRAY_F32_A = types.Array(types.float32, 1, "A")
_ARRAY_F64_C = types.Array(types.float64, 1, "C")
_ARRAY_F32_C = types.Array(types.float32, 1, "C")


@njit(cache=True)
def new_unicode_f64_dict():
    """An empty typed ``Dict`` with ``str`` keys and float64 values (the memo-cache type of the information-theory kernels)."""
    return Dict.empty(key_type=types.unicode_type, value_type=types.float64)


@njit(cache=True)
def set_unicode_f64(cache, key, value):
    """``cache[key] = value`` on a ``str -> float64`` typed dict."""
    cache[key] = value


@njit(cache=True)
def new_f64_a_list():
    """An empty typed list of 1-D float64 arrays of any layout."""
    return List.empty_list(_ARRAY_F64_A)


@njit(cache=True)
def new_f32_a_list():
    """An empty typed list of 1-D float32 arrays of any layout."""
    return List.empty_list(_ARRAY_F32_A)


@njit(cache=True)
def new_f64_c_list():
    """An empty typed list of C-contiguous 1-D float64 arrays."""
    return List.empty_list(_ARRAY_F64_C)


@njit(cache=True)
def new_f32_c_list():
    """An empty typed list of C-contiguous 1-D float32 arrays."""
    return List.empty_list(_ARRAY_F32_C)


@njit(cache=True)
def append_array(items, array):
    """``items.append(array)`` on a typed list of 1-D arrays."""
    items.append(array)
