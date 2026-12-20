"""Every MDLP split test permutes its labels through the shared shuffle the honest null draws with."""

import numpy as np
import pytest


@pytest.mark.parametrize("seed", [0, 1, 99, 123456789])
def test_shared_shuffle_is_the_honest_null_permutation(seed):
    """The labels every MDLP split test permutes are read through the permutation the honest null draws for the same seed (``seeded_permutation``)."""
    from mlframe.feature_selection.filters._numba_utils_shared import seeded_permutation
    from mlframe.feature_selection.filters._numba_utils_shuffle import shuffle_labels_into

    y = np.random.default_rng(seed).integers(0, 5, 300).astype(np.int64)
    out = np.empty_like(y)
    shuffle_labels_into(y, out, seed)
    assert np.array_equal(out, y[seeded_permutation(len(y), seed)])
    assert np.array_equal(np.sort(out), np.sort(y))


def test_twin_modules_have_no_private_permutation_draw():
    """Every MDLP split test draws through ``shuffle_labels_into``: none of the twin modules calls numba's ``np.random`` on its own (a private copy is how the streams drifted apart)."""
    import ast
    import inspect
    import textwrap

    from mlframe.feature_selection.filters import _mdlp_validated_split

    for mod, funcs in ((_mdlp_validated_split, ("_permutation_null_gain_njit", "_mdlp_permutation_batch_njit")),):
        for name in funcs:
            fn = getattr(mod, name)
            # Under NUMBA_DISABLE_JIT the decorator returns the plain function, which has no ``py_func``.
            tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(fn, "py_func", fn))))
            called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            random_attrs = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "random"]
            assert "shuffle_labels_into" in called, f"{mod.__name__}.{name} must draw through shuffle_labels_into"
            assert not random_attrs, f"{mod.__name__}.{name} must not draw from numba's np.random"
