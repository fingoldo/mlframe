"""The device shared-Z conditional MI equals the host loop's values for conditioning sets of any width (1, 2, 24 columns), with several target columns and mixed bin counts."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._dynamic_cluster_discovery import _dcd_cmi_long_z_gpu as G
from mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_member_rank_batch import _cmi_loop_shared_z

pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")


def _data(n=40000, k=40, seed=0):
    """Integer codes of mixed bin counts; the first column depends on a few others so the CMI values are not all zero."""
    rng = np.random.default_rng(seed)
    nb = rng.integers(3, 12, k).astype(np.int64)
    data = np.stack([rng.integers(0, nb[j], n) for j in range(k)], axis=1).astype(np.int8)
    data[:, 0] = np.minimum(data[:, 5] + data[:, 7] + rng.integers(0, 2, n), nb[0] - 1)
    data[:, 1] = np.minimum(data[:, 0] + rng.integers(0, 2, n), nb[1] - 1)
    return data, nb


@pytest.mark.parametrize("zw,tw", [(1, 1), (2, 1), (24, 1), (12, 2)])
def test_device_equals_host_loop(zw, tw):
    """Every candidate's value equals the host loop's to double rounding."""
    data, nb = _data()
    target = np.arange(0, tw, dtype=np.int64)
    z = np.arange(10, 10 + zw, dtype=np.int64)
    cand = np.arange(tw, 10, dtype=np.int64)
    ref = np.asarray(_cmi_loop_shared_z(data, cand, target, z, nb))
    got = G.cmi_columns_shared_z_device(data, cand, target, z, nb)
    assert got is not None and np.allclose(got, ref, rtol=1e-9, atol=1e-11)


def test_single_candidate_and_no_candidates():
    """One candidate is one value; none is an empty vector."""
    data, nb = _data(seed=1)
    z = np.arange(10, 20, dtype=np.int64)
    target = np.asarray([0], dtype=np.int64)
    ref = np.asarray(_cmi_loop_shared_z(data, np.asarray([3], dtype=np.int64), target, z, nb))
    assert np.allclose(G.cmi_columns_shared_z_device(data, np.asarray([3], dtype=np.int64), target, z, nb), ref, rtol=1e-9, atol=1e-11)
    assert G.cmi_columns_shared_z_device(data, np.empty(0, dtype=np.int64), target, z, nb).shape == (0,)
