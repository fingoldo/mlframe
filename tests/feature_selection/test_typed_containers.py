"""The cached container helpers hand the kernels the same numba types the Python-side constructors did."""

from __future__ import annotations

import re
from pathlib import Path

import numba
import numpy as np
from numba import types
from numba.typed import Dict, List

from mlframe.feature_selection.filters import _numba_utils_typed_containers as tc

_FILTERS = Path(tc.__file__).parent


def _type_of(obj):
    """The numba type of a typed container; with the interpreter switch on (``Dict.empty`` is then a plain ``dict``) its Python class."""
    return type(obj) if numba.config.DISABLE_JIT else numba.typeof(obj)


def test_the_dict_is_the_type_the_kernels_were_compiled_for():
    """``typeof`` of a helper-made dict equals that of ``Dict.empty(unicode, float64)``, so no kernel signature changes."""
    made = tc.new_unicode_f64_dict()
    reference = Dict.empty(key_type=types.unicode_type, value_type=types.float64)
    assert _type_of(made) == _type_of(reference)
    tc.set_unicode_f64(made, "a,b", 1.5)
    tc.set_unicode_f64(made, "a,b", 2.5)
    assert dict(made.items()) == {"a,b": 2.5}


def test_the_lists_are_the_types_the_kernels_were_compiled_for():
    """Each list helper yields the numba type the Python-side construction did: inferred from the first append for the C lists, explicit for the A lists."""
    c64 = np.arange(4.0)
    c32 = np.arange(4.0, dtype=np.float32)
    inferred64, inferred32 = List(), List()
    inferred64.append(c64)
    inferred32.append(c32)
    cases = (
        (tc.new_f64_c_list, [c64], numba.typeof(inferred64).dtype),
        (tc.new_f32_c_list, [c32], numba.typeof(inferred32).dtype),
        # numba.typeof cannot type an EMPTY list, so the explicit A-layout element types are spelled out
        (tc.new_f64_a_list, [np.arange(8.0)[::2], c64], types.Array(types.float64, 1, "A")),
        (tc.new_f32_a_list, [c32[::2], c32], types.Array(types.float32, 1, "A")),
    )
    for factory, arrays, expected in cases:
        made = factory()
        for a in arrays:
            tc.append_array(made, a)
        assert numba.typeof(made).dtype == expected
        assert len(made) == len(arrays)
        for got, want in zip(made, arrays):
            np.testing.assert_array_equal(got, want)


_PYTHON_SIDE_CREATION = re.compile(r"Dict\.empty\(\s*key_type\s*=\s*types\.unicode_type")


def test_no_python_side_unicode_dict_creation_in_the_fit_path():
    """A ``Dict.empty`` called from Python compiles numba's dict methods in every process (about 5 s); only code already inside a kernel may call it."""
    allowed = {"_numba_utils_typed_containers.py", "_fleuret_confidence_prange.py"}  # both build inside an @njit body
    offenders = [p.name for p in _FILTERS.rglob("*.py") if p.name not in allowed and "_benchmarks" not in p.parts and _PYTHON_SIDE_CREATION.search(p.read_text(encoding="utf-8"))]
    assert not offenders, f"build the unicode->float64 memo dict with _numba_utils_typed_containers.new_unicode_f64_dict(): {offenders}"


_MEMO = {"0": 0.25, "1,2": -1.5, "3|4,5": 1e-300, "": 7.0, "ünï": 2.0**60, "9": float("inf")}


def _reference_dict(mapping):
    """The dict the Python-side ``numba_dict[k] = v`` loop built."""
    d = Dict.empty(key_type=types.unicode_type, value_type=types.float64)
    for k, v in mapping.items():
        d[k] = v
    return d


def test_a_dict_filled_in_a_kernel_equals_one_filled_from_python():
    """Same type, same items, same order, same float64 values as the Python-side fill it replaces."""
    made = tc.typed_dict_from(_MEMO)
    ref = _reference_dict(_MEMO)
    assert _type_of(made) == _type_of(ref)
    assert list(made.items()) == list(ref.items()) == list(_MEMO.items())
    assert len(tc.typed_dict_from(None)) == 0 and len(tc.typed_dict_from({})) == 0


def test_a_key_holding_the_separator_is_stored_unchanged():
    """The joined-key transport must not split such a key: it falls back to one insert per key and reads back key by key."""
    odd = {"a\x00b": 1.0, "c": 2.0, "\x00": 3.0}
    made = tc.typed_dict_from(odd)
    assert list(made.items()) == list(odd.items())
    assert tc.typed_items(made) == list(odd.items())
    assert tc.typed_to_dict(made) == odd


def test_the_read_helpers_answer_like_the_python_operations_on_a_typed_dict_and_a_plain_dict():
    """len / in / get / items / keys / dict() / set of the helpers equal the dict operations, for the typed dict and for a plain one."""
    typed = tc.typed_dict_from(_MEMO)
    for cache in (typed, dict(_MEMO)):
        assert tc.typed_len(cache) == len(_MEMO)
        for key in [*_MEMO, "missing", "0 "]:
            assert tc.typed_contains(cache, key) == (key in _MEMO)
            assert tc.typed_get(cache, key) == _MEMO.get(key)
            assert tc.typed_get(cache, key, -1.0) == _MEMO.get(key, -1.0)
        assert tc.typed_items(cache) == list(_MEMO.items())
        assert tc.typed_keys(cache) == list(_MEMO)
        assert tc.typed_to_dict(cache) == _MEMO
    empty = tc.new_unicode_f64_dict()
    assert tc.typed_len(empty) == 0 and tc.typed_items(empty) == [] and tc.typed_to_dict(empty) == {}


def test_typed_set_writes_both_kinds_of_mapping():
    """``typed_set`` is ``cache[key] = value`` for a typed dict and a plain dict, an overwrite keeps the position."""
    typed, plain = tc.typed_dict_from({"a": 1.0, "b": 2.0}), {"a": 1.0, "b": 2.0}
    for cache in (typed, plain):
        tc.typed_set(cache, "a", 5.0)
        tc.typed_set(cache, "c", 6.0)
        assert tc.typed_items(cache) == [("a", 5.0), ("b", 2.0), ("c", 6.0)]
