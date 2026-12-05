"""The Python-loop null path with the CPU cut provider equals the production njit ``honest_validated_null_columns`` bit for bit."""

import numpy as np
import pytest

from tests.feature_selection.gpu.test_mdlp_oos_honest_null_twin import _fixture

from mlframe.feature_selection.filters._mdlp_oos_honest_njit import honest_validated_null_columns
from mlframe.feature_selection.filters._mdlp_oos_null_pyloop import honest_null_columns_pyloop


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_pyloop_cpu_equals_production_bit_for_bit(seed):
    """The Python-loop null with the host provider equals the production null bit for bit."""
    fx = _fixture(seed)
    ref_plain, ref_corr = honest_validated_null_columns(seed=seed, **fx)
    got_plain, got_corr = honest_null_columns_pyloop(seed=seed, **fx)
    np.testing.assert_array_equal(got_plain, ref_plain)
    np.testing.assert_array_equal(got_corr, ref_corr)


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_pyloop_device_provider_equals_cpu_provider_bit_for_bit(seed):
    """The Python-loop null with the device provider equals the one with the host provider bit for bit."""
    cupy = pytest.importorskip("cupy")
    from tests.feature_selection.gpu._gpu_support import has_device

    if not has_device(cupy):
        pytest.skip("no usable CUDA device")
    from mlframe.feature_selection.filters._mdlp_oos_null_pyloop import device_cuts, honest_null_columns_pyloop

    fx = _fixture(seed)
    cpu_plain, cpu_corr = honest_null_columns_pyloop(seed=seed, **fx)
    dev_plain, dev_corr = honest_null_columns_pyloop(seed=seed, cuts_provider=device_cuts, **fx)
    np.testing.assert_array_equal(dev_plain, cpu_plain)
    np.testing.assert_array_equal(dev_corr, cpu_corr)


def test_provider_choice_is_cpu_when_the_cache_does_not_pick_the_device():
    """Without a device choice in the cache the provider is the host one."""
    from mlframe.feature_selection.filters._mdlp_oos_null_pyloop import cpu_cuts, cuts_provider_for

    assert cuts_provider_for(5_000) is cpu_cuts
