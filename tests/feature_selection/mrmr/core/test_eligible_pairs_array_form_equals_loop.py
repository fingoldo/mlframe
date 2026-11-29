"""``_eligible_pairs`` (array form) selects the pairs, in order, with the values of the per-pair loop it replaced."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step._step_pairs_rank import _eligible_pairs


def _loop(sorted_pairs, cached, checked, numeric):
    """The reference: the per-pair loop of the prepass."""
    out = ([], [], [], [], [])
    for pk, pmi in sorted_pairs.items():
        if len(pk) != 2 or pk in checked or pk[0] not in numeric or pk[1] not in numeric:
            continue
        m0, m1 = cached[(pk[0],)], cached[(pk[1],)]
        ies = m0 + m1
        if ies <= 0:
            continue
        for lst, v in zip(out, (pk, pmi, ies, m0, m1)):
            lst.append(v)
    return out


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_equals_the_loop(dtype):
    """Random pair MIs with non-numeric operands, checked pairs, zero MIs, 1- and 3-tuples among the keys."""
    rng = np.random.default_rng(0)
    p = 40
    numeric = {int(v) for v in rng.choice(p, 30, replace=False)}
    cached = {(v,): dtype(rng.uniform(-0.01, 0.2) if rng.uniform() < 0.9 else 0.0) for v in range(p)}
    pairs = {}
    for a in range(p):
        for b in range(a + 1, p):
            pairs[(a, b)] = dtype(rng.uniform(0, 0.3))
    pairs[(1,)] = dtype(0.1)
    pairs[(1, 2, 3)] = dtype(0.1)
    checked = {k for k in list(pairs)[::17] if len(k) == 2}
    want = _loop(pairs, cached, checked, numeric)
    got = _eligible_pairs(pairs, cached, checked, numeric)
    assert got[0] == want[0]
    assert len(got) == len(want)
    assert got[1:] and want[1:]
    for g, w in zip(got[1:], want[1:]):
        assert np.allclose(np.asarray(g, dtype=np.float64), np.asarray(w, dtype=np.float64), rtol=1e-6, atol=0)
