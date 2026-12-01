"""The device scan grid of the Fourier refinement has the values and counts of the host one."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _fourier_batch_gpu as FB


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        cp.zeros(1)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="needs a CUDA device")


@pytest.mark.parametrize("half, step", [FB._REFINE_COARSE, FB._REFINE_FINE])
def test_device_scan_equals_the_host_scan(half, step):
    """Centres near the lower clip (0.05), in the middle and large: identical grids up to the padding width, identical counts."""
    centers = np.array([0.02, 0.06, 0.5, 1.37, 7.9, 23.456])
    host_mat, host_cnt = FB._scan_freqs(centers, half, step)
    dev_mat, dev_cnt = FB._scan_freqs_dev(cp, cp.asarray(centers), half, step)
    dev_mat, dev_cnt = cp.asnumpy(dev_mat), cp.asnumpy(dev_cnt)
    np.testing.assert_array_equal(dev_cnt, host_cnt)
    w = host_mat.shape[1]
    np.testing.assert_array_equal(dev_mat[:, :w], host_mat)
    assert not dev_mat[:, w:].any()


def test_argmax_freq_dev_matches_the_host_pick():
    """The first maximum of each row, read from the frequency table."""
    power = cp.asarray(np.array([[0.1, 0.9, 0.9, 0.2], [0.5, 0.1, 0.0, 0.7]]))
    freqs = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    np.testing.assert_array_equal(cp.asnumpy(FB._argmax_freq_dev(cp, power, cp.asarray(freqs))), FB._argmax_freq(cp, power, freqs))
