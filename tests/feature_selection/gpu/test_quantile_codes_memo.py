"""A column coded before (same values, same bin count) is answered from the memo: the screens of a fit code the same raw columns for every target they test."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _gain_stats_codes_gpu as G
from mlframe.feature_selection.filters._fe_gain_stats import quantile_codes


@pytest.fixture(autouse=True)
def _fresh_memo(monkeypatch):
    """Every test starts from an empty memo and leaves the module's own one untouched."""
    from collections import OrderedDict

    monkeypatch.setattr(G, "_CODES_MEMO", OrderedDict())


def _columns(k: int, n: int, seed: int) -> list:
    """``k`` float32 columns of ``n`` normal values from ``seed``."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(n).astype(np.float32) for _ in range(k)]


def test_repeat_columns_are_not_coded_again(monkeypatch):
    """The second request for the same columns codes nothing; a request that adds a column codes only that one; the codes equal the host form."""
    coded: list = []
    real = G._coded_columns

    def counting(cols, bin_list):
        """Records the number of columns coded, then codes them."""
        coded.append(len(cols))
        return real(cols, bin_list)

    monkeypatch.setattr(G, "_coded_columns", counting)
    cols = _columns(4, 3000, 0)
    first = G.quantile_codes_columns(cols, [10, 20])
    again = G.quantile_codes_columns([c.copy() for c in cols], [10, 20])
    extra = _columns(1, 3000, 1)[0]
    wider = G.quantile_codes_columns([cols[2], extra, cols[0]], [10, 20])
    assert coded == [4, 1]
    for b, a, w in zip((10, 20), again, wider):
        ref = np.stack([quantile_codes(c, b) for c in cols])
        assert np.array_equal(a, ref) and a.dtype == np.int64
        assert np.array_equal(w, np.stack([quantile_codes(c, b) for c in (cols[2], extra, cols[0])]))
    assert all(np.array_equal(f, a) for f, a in zip(first, again))


def test_another_bin_count_or_changed_values_miss(monkeypatch):
    """The key is the values and the bin count: a changed value or another bin count codes the column again."""
    coded: list = []
    real = G._coded_columns
    monkeypatch.setattr(G, "_coded_columns", lambda cols, bl: (coded.append(len(cols)), real(cols, bl))[1])
    cols = _columns(2, 2000, 2)
    G.quantile_codes_columns(cols, 10)
    G.quantile_codes_columns(cols, 12)
    changed = [cols[0].copy(), cols[1]]
    changed[0][5] += 1.0
    got = G.quantile_codes_columns(changed, 10)
    assert coded == [2, 2, 1]
    assert np.array_equal(got[0][0], quantile_codes(changed[0], 10))


def test_a_request_larger_than_the_memo_bypasses_it(monkeypatch):
    """A request whose codes would not fit the memo is coded without it and stores nothing."""
    monkeypatch.setattr(G, "CODES_MEMO_MAX_BYTES", 1000)
    cols = _columns(2, 3000, 3)
    got = G.quantile_codes_columns(cols, 10)
    assert len(G._CODES_MEMO) == 0
    assert np.array_equal(got[0], np.stack([quantile_codes(c, 10) for c in cols]))


def test_the_memo_evicts_oldest_beyond_its_bytes(monkeypatch):
    """Stored codes never exceed the byte bound; the oldest columns go first."""
    monkeypatch.setattr(G, "CODES_MEMO_MAX_BYTES", 2 * 1000 + 10)
    a, b, c = _columns(3, 1000, 4)
    G.quantile_codes_columns([a], 10)
    G.quantile_codes_columns([b], 10)
    G.quantile_codes_columns([c], 10)
    assert sum(v.nbytes for v in G._CODES_MEMO.values()) <= G.CODES_MEMO_MAX_BYTES
    assert len(G._CODES_MEMO) == 2
    assert G._column_signature(a) not in {k[0] for k in G._CODES_MEMO}
