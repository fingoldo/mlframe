"""``_dense_renumber_device`` marks run starts through the stable argsort order and scatters the dense ids back in one launch each: the ids equal ``cupy.unique``'s inverse."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _mi_greedy_cmi_fe_steps as mod


@pytest.mark.parametrize("n,hi", [(1, 1), (2, 1), (100, 5), (50000, 300), (50000, 10**12)])
def test_ids_equal_unique_inverse(n, hi):
    """Repeated, negative and huge int64 keys: the dense ids and their count equal ``cupy.unique(return_inverse=True)``."""
    keys = cp.asarray(np.random.default_rng(n + hi).integers(-hi, hi + 1, n).astype(np.int64))
    inv, k = mod._dense_renumber_device(cp, keys)
    uniq, ref = cp.unique(keys, return_inverse=True)
    assert inv.dtype == cp.int64
    np.testing.assert_array_equal(cp.asnumpy(inv), cp.asnumpy(ref).ravel())
    assert int(k) == int(uniq.size)


def test_strided_keys():
    """A column view of a key matrix (the callers' first key) is read as its values."""
    m = cp.asarray(np.random.default_rng(3).integers(0, 7, (1000, 3)).astype(np.int64))
    inv, k = mod._dense_renumber_device(cp, m[:, 1])
    uniq, ref = cp.unique(m[:, 1], return_inverse=True)
    np.testing.assert_array_equal(cp.asnumpy(inv), cp.asnumpy(ref).ravel())
    assert int(k) == int(uniq.size)


def test_the_fused_kernels_run(monkeypatch):
    """The run-start and scatter kernels each run once."""
    calls = []
    real_start, real_scatter = mod._run_start_kernel, mod._scatter_dense_kernel

    def start(cp_):
        """Count the run-start kernel."""
        calls.append("start")
        return real_start(cp_)

    def scatter(cp_):
        """Count the scatter kernel."""
        calls.append("scatter")
        return real_scatter(cp_)

    monkeypatch.setattr(mod, "_run_start_kernel", start)
    monkeypatch.setattr(mod, "_scatter_dense_kernel", scatter)
    mod._dense_renumber_device(cp, cp.arange(10, dtype=cp.int64) % 3)
    assert calls == ["start", "scatter"]
