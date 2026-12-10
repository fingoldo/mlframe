"""``_scan_best_corrs`` builds each group's operand block and pair indices from arrays; the |corr| of every pair equals the one the per-pair walk (a dict and two index lists per group) gave."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_prevalence as sp


def _reference(scan_pks, ya_pre, cached_operand, monkey_rows_per_block):
    """The per-pair walk of the scan before the array form, on the same groups and the same kernel."""
    from mlframe.feature_selection.filters._fe_usability_signal import _corr_stride, _crit_np_dtype
    from mlframe.feature_selection.filters.batch_pair_usability_corr_gpu import ALL_PAIR_FORM_IDS, dispatch_batch_pair_usability_corr

    stride = _corr_stride(ya_pre.shape[0])
    dtype = _crit_np_dtype()
    y = np.asarray(ya_pre[::stride] if stride > 1 else ya_pre, dtype=dtype)
    n_ops = len({i for pk in scan_pks for i in pk})
    chunk = max(1, min(n_ops, monkey_rows_per_block // 2))
    groups = sp._pair_groups_by_chunk(scan_pks, chunk)
    corr = np.full(len(scan_pks), -1.0)
    for key in sorted(groups):
        positions = groups[key]
        row_of: dict = {}
        rows: list = []
        for pos in positions:
            for idx in scan_pks[pos]:
                if idx not in row_of:
                    row_of[idx] = len(rows)
                    op = cached_operand(idx)
                    rows.append(np.asarray(op[::stride] if stride > 1 else op, dtype=dtype))
        pa = np.array([row_of[scan_pks[p][0]] for p in positions], dtype=np.int64)
        pb = np.array([row_of[scan_pks[p][1]] for p in positions], dtype=np.int64)
        c, _ = dispatch_batch_pair_usability_corr(y, np.vstack(rows), pa, pb, form_ids=ALL_PAIR_FORM_IDS)
        corr[np.asarray(positions, dtype=np.int64)] = c.max(axis=1)
    return corr


@pytest.mark.parametrize("rows_per_block", [64, 100, 10_000])
@pytest.mark.parametrize("seed", [0, 1])
def test_array_grouping_equals_the_per_pair_walk(monkeypatch, rows_per_block, seed):
    """Several groups (a block of 64 or 100 operand rows over 150 operands) and one group: every pair's best-form |corr| is the reference value, bit for bit."""
    rng = np.random.default_rng(seed)
    n, p = 2000, 150
    ops = {i: rng.standard_normal(n).astype(np.float32) for i in range(p)}
    y = (ops[3] * ops[7] + 0.1 * rng.standard_normal(n)).astype(np.float32)
    pairs = [(int(i), int(j)) for i in range(p) for j in range(i + 1, p)]
    rng.shuffle(pairs)
    pairs = [tuple(int(v) for v in pr) for pr in pairs]
    row_bytes = n * 4
    monkeypatch.setattr(sp, "_prescan_budget_bytes", lambda rows, dtype: (rows_per_block * row_bytes, row_bytes))
    groups = sp._pair_groups_by_chunk(pairs, max(1, min(p, rows_per_block // 2)))
    assert (len(groups) > 1) == (rows_per_block < p)
    got = sp._scan_best_corrs(pairs, y, lambda i: ops[i])
    ref = _reference(pairs, y, lambda i: ops[i], rows_per_block)
    np.testing.assert_array_equal(got, ref)
    assert pairs[int(np.argmax(got))] in {(3, 7), (7, 3)}
