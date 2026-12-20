"""The within-stratum permutation null runs its narrow route without a device generator (the shuffle seed is a host mix of the call's seed), reuses the memoized stratum run starts, gathers the
target as bytes in one launch, and reduces the null vector to its floor and mean in one launch on the unsorted values: the floor and the mean equal numpy's quantile and mean of the same nulls."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _fe_cmi_perm_null_gpu as P
from mlframe.feature_selection.filters import _cmi_null_strata_gpu as G


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("m", [1, 2, 25, 257, 800, 801, 3000])
@pytest.mark.parametrize("q", [0.0, 0.5, 0.95, 1.0])
def test_floor_and_mean_equal_numpy(dtype, m, q):
    """Both routes (the one-block select up to ``_FLOOR_MEAN_MAX_M`` values, the sort above) give numpy's linear quantile and the mean, ties included."""
    r = np.random.default_rng(m)
    v = r.standard_normal(m).astype(dtype)
    v[: m // 3] = np.round(v[: m // 3])
    floor, mean = P._floor_mean_from_nulls_dev(cp, cp.asarray(v), q)
    v64 = v.astype(np.float64)
    assert floor == pytest.approx(float(np.quantile(v64, q)), rel=1e-12, abs=1e-12)
    assert mean == pytest.approx(float(v64.mean()), rel=1e-6 if dtype == np.float32 else 1e-12, abs=1e-7)


def test_the_select_route_does_not_sort(monkeypatch):
    """A null vector of at most ``_FLOOR_MEAN_MAX_M`` values is not sorted; a longer one is."""
    sorts = []
    real = P.device_sort
    monkeypatch.setattr(P, "device_sort", lambda a, *k, **kw: (sorts.append(int(a.size)), real(a, *k, **kw))[1])
    P._floor_mean_from_nulls_dev(cp, cp.arange(P._FLOOR_MEAN_MAX_M, dtype=cp.float64), 0.95)
    assert sorts == []
    P._floor_mean_from_nulls_dev(cp, cp.arange(P._FLOOR_MEAN_MAX_M + 1, dtype=cp.float64), 0.95)
    assert sorts == [P._FLOOR_MEAN_MAX_M + 1]


def test_a_nan_sorts_last_in_the_select():
    """The select ranks a NaN after every number, as the sort does."""
    v = cp.asarray(np.array([3.0, np.nan, 1.0, 2.0]))
    assert P._floor_mean_from_nulls_dev(cp, v, 0.0)[0] == 1.0
    assert np.isnan(P._floor_mean_from_nulls_dev(cp, v, 1.0)[0])


def test_the_generator_is_built_only_on_a_draw():
    """A ``_DeviceRng`` whose call only needs the shuffle seed never initialises the Philox generator; the seed is a pure function of the call's seed."""
    rs = P._DeviceRng(cp, 12345)
    a = cp.asnumpy(rs.seed_vector())
    assert rs._gen_obj is None
    assert np.array_equal(a, cp.asnumpy(P._DeviceRng(cp, 12345).seed_vector())) and not np.array_equal(a, cp.asnumpy(P._DeviceRng(cp, 12346).seed_vector()))
    rs.randint(0, 10, size=3, dtype=cp.int32)
    assert rs._gen_obj is not None


def test_conditional_null_narrow_route_takes_no_generator_and_no_searchsorted(monkeypatch):
    """The resident conditional null on many strata with byte codes: no Philox generator, no searchsorted, the target gathered as bytes; the floor and the mean stay in the null's range."""
    n = 60000
    r = np.random.default_rng(0)
    x = cp.asarray(r.integers(0, 6, n).astype(np.int64))
    y = r.integers(0, 2, n).astype(np.int64)
    z = cp.asarray(r.integers(0, 4000, n).astype(np.int64))
    built, gathered = [], []
    real_gen, real_gather = P._DeviceRng._gen.fget, G.gather_u8
    monkeypatch.setattr(P._DeviceRng, "_gen", property(lambda self: (built.append(1), real_gen(self))[1]))
    monkeypatch.setattr(G, "gather_u8", lambda *a: (gathered.append(1), real_gather(*a))[1])
    monkeypatch.setattr(cp, "searchsorted", lambda *a, **k: pytest.fail("searchsorted ran"))
    floor, mean = P.conditional_perm_null_gpu(x, y, z, order=None, z_rank=None, n_permutations=25, quantile=0.95, seed=1, salt=2, codes_trusted=True)
    assert built == [] and gathered == [1]
    assert 0.0 <= mean <= floor < 1.0
