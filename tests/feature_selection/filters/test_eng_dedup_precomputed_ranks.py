"""Reading the pairs of the pre-ranked candidates from the |Spearman| table gives the scan the same keep / drop sets as comparing every pair one at a time."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _eng_dedup_rank_table_gpu as G
from mlframe.feature_selection.filters import _eng_dedup_rank_table_ktc as K
from mlframe.feature_selection.filters._mrmr_fit_impl import _eng_dedup_scan as S


def _frame(n=4000, seed=0):
    """Monotone twins, an independent column, a rounded (tied) twin, a constant column, a NaN-bearing twin."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n)
    cols = {
        "a": base,
        "a_exp": np.exp(base),
        "a_cube": base**3,
        "b": rng.normal(size=n),
        "b_round": np.round(rng.normal(size=n), 1),
        "const": np.full(n, 3.0),
        "a_nan": np.where(rng.random(n) < 0.05, np.nan, base**3),
        "c": rng.normal(size=n),
    }
    return pd.DataFrame(cols)


def _scan(X):
    """Keep and drop sets of the scan, with the strongest-first order fixed by name."""
    keep, drop, _arrs, _ranks = S.scan_engineered_duplicates(X, list(X.columns), set(), lambda a, b: a < b)
    return keep, drop


def _device_ok() -> bool:
    """Whether the device table answers here."""
    try:
        return G.rank_abs_corr_table_dev([np.arange(16, dtype=np.float32), np.arange(16, dtype=np.float32)[::-1].copy()]) is not None
    except Exception:
        return False


@pytest.mark.parametrize("side", ["host", pytest.param("device", marks=pytest.mark.skipif(not _device_ok(), reason="no usable CUDA device"))])
def test_table_route_keeps_and_drops_as_the_pairwise_scan(monkeypatch, side):
    """Same keep and drop sets with the table (host or device side) as with no table; the table route really ran and held the finite candidates."""
    X = _frame()
    table_fn = G.rank_abs_corr_table_host if side == "host" else G.rank_abs_corr_table_dev
    seen = []

    def spy(cols):
        """The chosen side's table, remembering its size."""
        out = table_fn(list(cols))
        seen.append(out.shape)
        return out

    monkeypatch.setattr(K, "rank_abs_corr_table_auto", spy)
    k1, d1 = _scan(X)
    monkeypatch.setattr(S, "_precompute_rank_table", lambda *a, **k: (None, {}))
    k0, d0 = _scan(X)
    assert seen == [(6, 6)], seen
    assert k1 == k0 and d1 == d0
    assert {"a_exp", "a_cube", "a_nan"} <= set(d1)


def test_host_and_device_tables_agree_with_numpy_spearman():
    """Both twins give |Spearman| of every pair, ties included, to the rounding of a float32 product."""
    rng = np.random.default_rng(3)
    n = 5000
    base = rng.standard_normal(n).astype(np.float32)
    cols = [base, np.tanh(base), np.round(base, 1), rng.standard_normal(n).astype(np.float32), -(base**3)]
    ranks = np.stack([pd.Series(c).rank(method="average").to_numpy() for c in cols])
    want = np.abs(np.corrcoef(ranks))
    host = G.rank_abs_corr_table_host(cols)
    assert np.allclose(host, want, atol=1e-5), np.max(np.abs(host - want))
    if _device_ok():
        dev = G.rank_abs_corr_table_dev(cols)
        assert np.allclose(dev, want, atol=1e-5), np.max(np.abs(dev - want))


def test_table_entry_is_swept_in_every_placement():
    """The table entry is registered with the shared placements (only host / host where cupy is absent: the device placements exist only with it)."""
    from mlframe.feature_selection.filters import _ktc_fallback as F

    want = F.SWEEP_PLACEMENTS if F._cupy_usable() else (("host", "host"),)
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == want
