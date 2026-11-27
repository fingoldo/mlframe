"""``_collect_prescan_pair_keys`` (array form) returns the keys of the per-pair loop it replaced, in its order."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._mrmr_fe_step._step_pairs_prevalence import _collect_prescan_pair_keys


def _loop(sorted_pairs, numeric, cached_operand, n_rows, max_prescan):
    """The reference loop."""
    out, scanned = [], 0
    for pk in reversed(sorted_pairs.keys()):
        if len(pk) != 2 or pk[0] not in numeric or pk[1] not in numeric:
            continue
        if max_prescan > 0 and scanned >= max_prescan:
            break
        scanned += 1
        a, b = cached_operand(pk[0]), cached_operand(pk[1])
        if a is None or a.shape[0] != n_rows or b is None or b.shape[0] != n_rows:
            continue
        out.append(pk)
    return out


def test_equals_the_loop_with_caps_and_unusable_operands():
    """Non-numeric operands, odd tuples, unusable columns and several caps."""
    rng = np.random.default_rng(1)
    p, n = 30, 50
    numeric = {int(v) for v in rng.choice(p, 24, replace=False)}
    cols = {i: (np.zeros(n) if i % 7 else np.zeros(n + 1)) for i in range(p)}
    cols[5] = None
    cop = lambda i: cols.get(i)
    pairs = {(a, b): rng.uniform() for a in range(p) for b in range(a + 1, p)}
    pairs[(2,)] = 0.1
    pairs[(1, 2, 3)] = 0.2
    for cap in (0, 1, 50, 10_000):
        want = _loop(pairs, numeric, cop, n, cap)
        got = _collect_prescan_pair_keys({}, pairs, None, numeric, cop, n, cap)
        assert got == want, cap
