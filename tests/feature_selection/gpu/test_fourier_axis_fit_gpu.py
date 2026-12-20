"""The device axis fit equals ``_fit_fourier_for_col`` on clean, heavy-tailed, spiked, tied and powered columns."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._orthogonal_univariate_fe._fourier_axis_fit_gpu import prefetch_axis_fits
from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe import _fit_fourier_for_col


def _columns(n=20_000):
    """Float32 columns of every regime the host rule distinguishes."""
    rng = np.random.default_rng(2)
    spiked = rng.standard_normal(n)
    spiked[:20] *= 1e5
    cols = {
        "gauss": rng.standard_normal(n),
        "spiked": spiked,
        "lognorm": rng.lognormal(size=n),
        "uniform": rng.random(n) * 7 - 3,
        "tied": rng.integers(0, 3, n).astype(float),
        "binary_mad0": (rng.random(n) > 0.9).astype(float),
    }
    return {k: v.astype(np.float32) for k, v in cols.items()}


@pytest.mark.parametrize("power", [1, 2])
def test_axis_fit_equals_host(power):
    """Same (lo, span) as the host rule for each column and power, collapsed-MAD columns included."""
    pytest.importorskip("cupy")
    cols = _columns()
    got = prefetch_axis_fits(cols, (power,), _fit_fourier_for_col)
    assert set(got) == {(c, power) for c in cols}
    for c, x in cols.items():
        xp = x if power == 1 else np.power(x, power)
        want = _fit_fourier_for_col(xp)
        np.testing.assert_allclose(got[(c, power)], want, rtol=2e-5, atol=1e-6, err_msg=c)


@pytest.mark.parametrize("n", [999, 1000, 4097])
def test_radix_select_medians_match_cupy_and_the_njit_twin(n):
    """The radix-select medians equal ``cupy.median`` (odd and even n, ties, negatives) and the njit twin's middle pair."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _fourier_axis_fit_gpu as m

    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(n)
    x = (rng.standard_normal((5, n)) * 7).astype(np.float32)
    x[1] = np.round(x[1])
    x[2] = -np.abs(x[2])
    got = cp.asnumpy(m._medians(cp, cp.asarray(x)))
    np.testing.assert_array_equal(got, cp.asnumpy(cp.median(cp.asarray(x), axis=1)))
    pair = m.median_pair_njit(x[3])
    assert got[3] == np.float32((pair[0] + pair[1]) * np.float32(0.5))
