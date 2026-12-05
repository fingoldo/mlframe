"""The host njit kernels that replaced numpy temporaries on the host side of the FE twin entries, against the numpy form kept here as the oracle."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_dominant_candidate import _N_BINS, _entropy_and_bias
from mlframe.feature_selection.filters._fe_interaction_prerank import _abs_col_corr
from mlframe.feature_selection.filters._fe_sufficient_summary import _shannon_entropy_nats


def _abs_col_corr_numpy(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Abs col corr numpy."""
    Mc = M - M.mean(axis=0)
    vc = v - v.mean()
    num = Mc.T @ vc
    den = np.sqrt((Mc * Mc).sum(axis=0) * float(vc @ vc))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0.0, num / den, 0.0)
    return np.abs(np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0))


@pytest.mark.parametrize("n,p", [(7, 1), (1000, 5), (5000, 16), (5000, 17), (3000, 70)])
def test_abs_col_corr_matches_numpy_including_a_constant_column(n, p):
    """Check that abs col corr matches numpy including a constant column."""
    rng = np.random.default_rng(n + p)
    M = rng.standard_normal((n, p))
    M[:, 0] = 3.0
    v = rng.standard_normal(n)
    np.testing.assert_allclose(_abs_col_corr(M, v), _abs_col_corr_numpy(M, v), atol=1e-12)


def test_abs_col_corr_float32_input_and_constant_target():
    """Check that abs col corr float32 input and constant target."""
    rng = np.random.default_rng(1)
    M = rng.standard_normal((2000, 9)).astype(np.float32)
    v = rng.standard_normal(2000).astype(np.float32)
    np.testing.assert_allclose(_abs_col_corr(M, v), _abs_col_corr_numpy(M.astype(np.float64), v.astype(np.float64)), atol=1e-5)
    assert not _abs_col_corr(M, np.full(2000, 2.0, dtype=np.float32)).any()


@pytest.mark.parametrize("n,k", [(1, 1), (1000, 3), (100_000, 40)])
def test_entropy_and_bias_matches_bincount(n, k):
    """Check that entropy and bias matches bincount."""
    c = np.random.default_rng(k).integers(0, k, n).astype(np.int64)
    p = np.bincount(c)
    p = p[p > 0] / n
    h, bias = _entropy_and_bias(c)
    assert h == pytest.approx(float(-(p * np.log(p)).sum()), abs=1e-13)
    assert bias == pytest.approx((_N_BINS - 1) * (len(p) - 1) / (2.0 * n))


def test_shannon_entropy_skips_negative_codes_and_is_zero_for_an_empty_column():
    """Check that shannon entropy skips negative codes and is zero for an empty column."""
    rng = np.random.default_rng(3)
    c = rng.integers(0, 12, 4000)
    c[::5] = -1
    kept = c[c >= 0]
    p = np.bincount(kept)
    p = p[p > 0] / kept.size
    assert _shannon_entropy_nats(c, 12) == pytest.approx(float(-(p * np.log(p)).sum()), abs=1e-13)
    assert _shannon_entropy_nats(np.empty(0, dtype=np.int64)) == 0.0
    assert _shannon_entropy_nats(np.full(50, -1)) == 0.0


def test_duplicate_operand_rank_corr_host_gives_nan_for_a_constant_side():
    """A constant operand carries no rank evidence: both host forms give NaN (as the device twin does), not the 1.0 of the ordinal ranks of its ties."""
    from mlframe.feature_selection.filters._fe_auto_escalation_corr_ktc import _host_pairs, _host_pairs_numpy

    rng = np.random.default_rng(5)
    x = rng.standard_normal(200)
    pairs = [(np.full(200, 2.0), np.full(200, 2.0)), (np.full(200, 2.0), x), (x, np.full(200, -1.0)), (x, x * 3.0 + 1.0), (x, rng.standard_normal(200))]
    fast, ref = _host_pairs(pairs), _host_pairs_numpy(pairs)
    assert np.isnan(fast[:3]).all() and np.isnan(ref[:3]).all()
    assert fast[3] == pytest.approx(1.0) and ref[3] == pytest.approx(1.0)
    np.testing.assert_allclose(fast[3:], ref[3:], atol=1e-12)
