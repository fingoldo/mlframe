"""The array form of the order-1 feasibility keeps exactly the candidates ``should_skip_candidate`` keeps, in order, with ``nexisting`` 0."""

from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters._evaluation_candidate import feasible_single_candidates, should_skip_candidate


def _per_candidate(candidates, failed, added, gains, dcd):
    """The per-candidate loop the screen ran before."""
    out = []
    for cand_idx, X in enumerate(candidates):
        skip, nexisting = should_skip_candidate(
            cand_idx=cand_idx, X=X, interactions_order=1, failed_candidates=failed, added_candidates=added, expected_gains=gains,
            selected_vars=[], selected_interactions_vars=[], only_unknown_interactions=True, engineered_lineage=None, dcd_state=dcd,
        )
        if not skip:
            out.append((cand_idx, X, nexisting))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_the_array_form_keeps_what_the_loop_keeps(seed):
    """Random gains (zeros, NaN, negatives), failed and added sets, a prune mask shorter, equal or longer than the candidate list, or none."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 300))
    candidates = [(i,) for i in range(n)]
    gains = np.where(rng.random(n + 5) < 0.6, 0.0, rng.standard_normal(n + 5))
    gains[rng.random(n + 5) < 0.05] = np.nan
    failed = set(rng.integers(0, n + 10, int(rng.integers(0, 20))).tolist())
    added = {np.int64(c) for c in rng.integers(0, n, int(rng.integers(0, 10)))}
    m = int(rng.integers(0, n + 20))
    dcd = SimpleNamespace(pool_pruned_mask=rng.random(m) < 0.3) if seed % 3 else (None if seed % 2 else SimpleNamespace(pool_pruned_mask=None))
    assert feasible_single_candidates(candidates, failed, added, gains, dcd) == _per_candidate(candidates, failed, added, gains, dcd)


def test_a_short_or_non_array_gains_vector_falls_back():
    """``None`` (the caller runs the per-candidate loop) when ``expected_gains`` does not cover every candidate or is not an array."""
    cands = [(0,), (1,), (2,)]
    assert feasible_single_candidates(cands, set(), set(), np.zeros(2), None) is None
    assert feasible_single_candidates(cands, set(), set(), [0.0, 0.0, 0.0], None) is None
