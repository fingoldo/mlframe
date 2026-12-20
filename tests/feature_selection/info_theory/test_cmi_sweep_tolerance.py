"""The CMI crossover sweep accepts the CUDA output as equivalent to the host's: with a float32 device output its tolerance must admit the float32 rounding, else every CUDA
cell is rejected and the tuning cache sends the batched CMI to the host whatever the timings."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters.info_theory import _cmi_cuda as cm
from mlframe.feature_selection.filters.info_theory import _cmi_cuda_ktc as K

pytestmark = pytest.mark.skipif(not cm.cupy_available(), reason="no CUDA/cupy GPU available")


@pytest.mark.parametrize("n,p", [(20000, 16), (30000, 256)])
def test_cuda_cells_pass_the_sweep_tolerance(n, p):
    """The device values of a sweep cell are within the sweep's own tolerance of the host values."""
    args = K._make_cmi_inputs({"n_samples": n, "p": p})
    assert args[0].dtype == np.int8
    host = K._cmi_variant(*args, backend="cpu")
    device = K._cmi_variant(*args, backend="cuda")
    rtol, atol = K._cmi_equiv_tolerance()
    np.testing.assert_allclose(device, host, rtol=rtol, atol=atol)
