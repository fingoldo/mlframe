"""The float32-edge count kernel gives the codes of the double-precision count, the edges rounded up to float32 and values placed at and around every edge."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _qbin_block_gpu as Q


def _device_ok() -> bool:
    """Whether a CUDA device can run a kernel."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="no CUDA device")


@pytest.mark.parametrize("nbins", [3, 10, 31])
@pytest.mark.parametrize("two_class", [True, False])
def test_narrow_f32_codes_equal_the_double_count(nbins, two_class):
    """Gaussian, rounded, tiny-magnitude and constant columns plus the neighbours of their edges: identical codes in int8."""
    rng = np.random.default_rng(nbins)
    v = rng.standard_normal((24, 5000)).astype(np.float32)
    v[::4] = np.round(v[::4] * 2) / 2
    v[1::6] *= np.float32(1e-30)
    v[5] = 2.5
    q = np.quantile(v.astype(np.float64), np.linspace(0, 1, nbins + 1), axis=1).T
    for j in range(v.shape[0]):  # the float32 neighbours of each double edge, written over some values
        near = np.concatenate([np.nextafter(q[j].astype(np.float32), np.float32(np.inf)), np.nextafter(q[j].astype(np.float32), np.float32(-np.inf)), q[j].astype(np.float32)])
        v[j, : near.size] = near
    vd = cp.asarray(v)
    ref = Q.sync_free_qbin_codes_block(cp, vd, nbins, edge_double=True, two_class=two_class).get()
    got = Q.sync_free_qbin_codes_block(cp, vd, nbins, edge_double=True, two_class=two_class, out_dtype=np.int8)
    assert got.dtype == cp.int8
    np.testing.assert_array_equal(got.get(), ref)


def test_edges_rounded_up_are_the_least_float32_not_below():
    """Each rounded edge is >= the double edge and its float32 predecessor is below it; +-inf and float32-exact edges are kept."""
    e = cp.asarray([[0.1, -0.1, 1.0, 1e39, np.inf, 1.0 / 3.0]])
    r = Q._edges_rounded_up_f32(cp, e).get()
    eh = e.get()
    assert np.all(r.astype(np.float64) >= eh)
    prev = np.nextafter(r, np.float32(-np.inf)).astype(np.float64)
    assert np.all((prev < eh) | ~np.isfinite(r))
    assert r[0, 2] == 1.0 and np.isinf(r[0, 3]) and np.isinf(r[0, 4])
