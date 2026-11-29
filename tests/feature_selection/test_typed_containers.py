"""The cached container helpers hand the kernels the same numba types the Python-side constructors did."""

from __future__ import annotations

import re
from pathlib import Path

import numba
import numpy as np
from numba import types
from numba.typed import Dict, List

from mlframe.feature_selection.filters import _typed_containers as tc

_FILTERS = Path(tc.__file__).parent


def test_the_dict_is_the_type_the_kernels_were_compiled_for():
    """``typeof`` of a helper-made dict equals that of ``Dict.empty(unicode, float64)``, so no kernel signature changes."""
    made = tc.new_unicode_f64_dict()
    reference = Dict.empty(key_type=types.unicode_type, value_type=types.float64)
    assert numba.typeof(made) == numba.typeof(reference)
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
        (tc.new_f64_c_list, [c64], numba.typeof(inferred64)),
        (tc.new_f32_c_list, [c32], numba.typeof(inferred32)),
        (tc.new_f64_a_list, [np.arange(8.0)[::2], c64], numba.typeof(List.empty_list(types.Array(types.float64, 1, "A")))),
        (tc.new_f32_a_list, [c32[::2], c32], numba.typeof(List.empty_list(types.Array(types.float32, 1, "A")))),
    )
    for factory, arrays, expected in cases:
        made = factory()
        for a in arrays:
            tc.append_array(made, a)
        assert numba.typeof(made) == expected
        assert len(made) == len(arrays)
        for got, want in zip(made, arrays):
            np.testing.assert_array_equal(got, want)


_PYTHON_SIDE_CREATION = re.compile(r"Dict\.empty\(\s*key_type\s*=\s*types\.unicode_type")


def test_no_python_side_unicode_dict_creation_in_the_fit_path():
    """A ``Dict.empty`` called from Python compiles numba's dict methods in every process (about 5 s); only code already inside a kernel may call it."""
    allowed = {"_typed_containers.py", "_fleuret_confidence_prange.py"}  # both build inside an @njit body
    offenders = [p.name for p in _FILTERS.rglob("*.py") if p.name not in allowed and "_benchmarks" not in p.parts and _PYTHON_SIDE_CREATION.search(p.read_text(encoding="utf-8"))]
    assert not offenders, f"build the unicode->float64 memo dict with _typed_containers.new_unicode_f64_dict(): {offenders}"
