"""Parity of ``_fe_mi_contract_twin_gpu.quantize_mi_tiebreak_dev`` against the host ``quantize_mi_tiebreak`` applied per value."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_mi_contract import quantize_mi_tiebreak
from mlframe.feature_selection.filters._fe_mi_contract_twin_gpu import _cuda_available, quantize_mi_tiebreak_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,_tol_rel", [("double", 1e-12), ("float", 1e-5)])
@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed, real, _tol_rel):
    """Device MI tiebreak quantization matches the host quantize_mi_tiebreak element-wise on random MI values with NaN and inf injected."""
    rng = np.random.default_rng(seed)
    quantum = 1e-4
    mi = rng.random(5000) * 0.5
    mi[::500] = np.nan
    mi[7] = np.inf
    dt = np.float64 if real == "double" else np.float32
    mi = mi.astype(dt)
    host = np.array([quantize_mi_tiebreak(float(v), quantum) for v in mi])
    dev = np.asarray(quantize_mi_tiebreak_dev(mi, quantum, real).get()).astype(np.float64)
    finite = np.isfinite(host)
    # float32 division can round a tie the other way: the difference is then exactly one quantum
    err = float(np.max(np.abs(dev[finite] - host[finite])))
    nonfinite_ok = bool(np.all((dev[~finite] == host[~finite]) | (np.isnan(dev[~finite]) & np.isnan(host[~finite]))))
    print(f"quantize_mi real={real} seed={seed} max_abs_err={err:.3e} quantum={quantum}")
    assert nonfinite_ok
    assert err <= (1e-12 if real == "double" else quantum * 1.0001), err
