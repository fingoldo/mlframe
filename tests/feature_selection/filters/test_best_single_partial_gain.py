"""``find_best_partial_gain`` over single-column candidates (the array path) returns what the per-entry loop returns: the same key and gain, NaN and -LARGE gains
never chosen, ties resolved to the first key in dict order."""

from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters._evaluation_driver import find_best_partial_gain
from mlframe.feature_selection.filters._internals import LARGE_CONST


def _loop(partial_gains, failed, added, candidates, selected_vars, skip_indices, dcd_state):
    """The per-entry loop, as it reads for every candidate order."""
    best, best_key = -LARGE_CONST, None
    sel = set(selected_vars)
    mask = getattr(dcd_state, "pool_pruned_mask", None) if dcd_state is not None else None
    for key, (gain, _k) in partial_gains.items():
        if key in failed or key in added or key in skip_indices:
            continue
        if any(s in sel for s in candidates[key]):
            continue
        if mask is not None and all(0 <= int(c) < mask.shape[0] and bool(mask[int(c)]) for c in candidates[key]):
            continue
        if gain > best:
            best, best_key = gain, key
    return best, best_key


_KINDS = {"float": float, "float32": np.float32, "float64": np.float64}  # Intentional float64: the stored gain types the array path reads


@pytest.mark.parametrize("kind", ["float", "float32", "float64", "mixed"])
@pytest.mark.parametrize("seed", range(20))
def test_the_array_path_matches_the_loop(seed, kind):
    """Random partial gains with ties, NaN and -LARGE entries, failed/added/skip sets, selected columns and a DCD mask of any length (or none), stored as python floats, single or
    double precision scalars (the screen stores the criterion dtype) or a mix."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 200))
    candidates = [(int(c),) for c in rng.permutation(n + 50)[:n]]
    keys = rng.permutation(n)[: int(rng.integers(1, n + 1))]
    vals = np.round(rng.standard_normal(keys.size), 1)  # rounded: ties
    vals[rng.random(keys.size) < 0.05] = np.nan
    vals[rng.random(keys.size) < 0.05] = -LARGE_CONST
    types = [_KINDS[kind]] * keys.size if kind != "mixed" else [list(_KINDS.values())[i % 3] for i in range(keys.size)]
    partial = {int(k): (t(v), 0) for k, v, t in zip(keys, vals, types)}
    failed = set(rng.integers(0, n, 5).tolist())
    added = {np.int64(c) for c in rng.integers(0, n, 3)}
    skip = tuple(rng.integers(0, n, 2).tolist())
    selected = rng.integers(0, n + 50, int(rng.integers(0, 6))).tolist()
    dcd = SimpleNamespace(pool_pruned_mask=rng.random(int(rng.integers(0, n + 60))) < 0.2) if seed % 2 else None
    got = find_best_partial_gain(partial, failed, added, candidates, selected, skip, dcd)
    want = _loop(partial, failed, added, candidates, selected, skip, dcd)
    assert got[1] == want[1] and (got[0] == want[0])


def test_nothing_qualifying_gives_no_key():
    """Every entry failed: ``(-LARGE_CONST, None)``."""
    assert find_best_partial_gain({0: (1.0, 0), 1: (2.0, 0)}, {0, 1}, set(), [(0,), (1,)], []) == (-LARGE_CONST, None)
