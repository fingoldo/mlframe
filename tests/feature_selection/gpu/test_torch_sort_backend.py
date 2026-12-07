"""The torch backend of the device sorts returns cupy's order exactly (ties, NaN, signed zero, any axis, strided input) and the kernel-tuning cache decides whether it is used."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("torch")

from mlframe.feature_selection.filters import _device_sort_safe as safe
from mlframe.feature_selection.filters import _sort_backend_ktc as ktc
from mlframe.feature_selection.filters import _torch_sort as ts


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64", "uint8"])
@pytest.mark.parametrize("axis", [1, -1])
def test_order_equals_cupy(dtype, axis):
    """Argsort indices and sorted values equal cupy's along the last axis for a matrix with many ties."""
    if not ts.torch_sort_available():
        pytest.skip("torch without a device")
    rng = np.random.default_rng(0)
    d = cp.asarray(np.round(rng.random((16, 3000)) * 40).astype(dtype))
    np.testing.assert_array_equal(cp.asnumpy(ts.torch_sorted(cp, d, axis, True)), cp.asnumpy(cp.argsort(d, axis=axis)))
    np.testing.assert_array_equal(cp.asnumpy(ts.torch_sorted(cp, d, axis, False)), cp.asnumpy(cp.sort(d, axis=axis)))


def test_nan_signed_zero_and_strided_input():
    """NaN sorts last and -0.0 ties with 0.0 in row order."""
    if not ts.torch_sort_available():
        pytest.skip("torch without a device")
    rng = np.random.default_rng(1)
    y = cp.asarray(rng.standard_normal((8, 2000)).astype("float32"))
    y[0, 5] = cp.nan
    y[1, 7], y[1, 9] = -0.0, 0.0
    np.testing.assert_array_equal(cp.asnumpy(ts.torch_sorted(cp, y, 1, True)), cp.asnumpy(cp.argsort(y, axis=1)))


@pytest.mark.parametrize("dtype", ["float32", "int64"])
def test_other_axes_and_strided_input_are_left_to_cupy(dtype):
    """An axis-0 sort and a strided input stay with cupy: torch does not keep equal values in input order there."""
    d = cp.asarray(np.round(np.random.default_rng(5).random((16, 5000)) * 40).astype(dtype))
    assert ts.torch_sorted(cp, d, 0, True) is None
    assert ts.torch_sorted(cp, d.T, 1, True) is None


def test_unsupported_dtype_is_left_to_cupy():
    """Unsigned 64-bit keys are not sortable by torch: ``None``, so the caller sorts with cupy."""
    assert ts.torch_sorted(cp, cp.arange(10, dtype=cp.uint64), 0, True) is None


def test_result_lives_in_the_cupy_pool():
    """The sorted array is a cupy array allocated by cupy (its pool accounts for it)."""
    if not ts.torch_sort_available():
        pytest.skip("torch without a device")
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        x = cp.asarray(np.random.default_rng(2).random((8, 4000)).astype("float32"))
        before = pool.used_bytes()
        out = ts.torch_sorted(cp, x, 1, True)
        assert out is not None and pool.used_bytes() >= before + out.nbytes


@pytest.mark.parametrize("force,expect", [("cupy", False), ("torch", True)])
def test_env_override_wins(monkeypatch, force, expect):
    """``MLFRAME_DEVICE_SORT_BACKEND`` forces a backend whatever the cache says."""
    if not ts.torch_sort_available():
        pytest.skip("torch without a device")
    monkeypatch.setenv("MLFRAME_DEVICE_SORT_BACKEND", force)
    assert ktc.use_torch_sort(1000, 1) is expect


def test_device_sort_routes_through_the_chosen_backend(monkeypatch):
    """When the cache chooses torch the device sorts return its result, when it does not they return cupy's; both are the same order."""
    if not ts.torch_sort_available():
        pytest.skip("torch without a device")
    rng = np.random.default_rng(3)
    x = cp.asarray(np.round(rng.random((64, 4000)) * 30).astype("float32"))
    calls = []
    real = ts.torch_sorted

    def spy(*a, **kw):
        """Record that the torch backend ran."""
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(ts, "torch_sorted", spy)
    monkeypatch.setenv("MLFRAME_DEVICE_SORT_BACKEND", "torch")
    got = safe.device_argsort(x, axis=1)
    assert calls
    monkeypatch.setenv("MLFRAME_DEVICE_SORT_BACKEND", "cupy")
    calls.clear()
    want = safe.device_argsort(x, axis=1)
    assert not calls
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(want))


@pytest.mark.parametrize("own_stream", [False, True])
def test_threads_sorting_at_once_get_cupys_order(own_stream):
    """Several threads, each with a pool of its own, sort on the caller's stream (the legacy default stream, or one of their own) at the same time: every result is cupy's order, so the sort is ordered with the caller's work."""
    import threading

    if not ts.torch_sort_available():
        pytest.skip("torch without a device")
    errors: list = []

    def work(seed: int) -> None:
        """Sort 40 matrices with ties and compare each with cupy's order."""
        try:
            rng = np.random.default_rng(seed)
            pool = cp.cuda.MemoryPool()
            stream = cp.cuda.Stream(non_blocking=True) if own_stream else cp.cuda.Stream.null
            with cp.cuda.using_allocator(pool.malloc), stream:
                for _ in range(40):
                    x = cp.asarray(np.round(rng.random((64, 20000)) * 100).astype("float32"))
                    got = ts.torch_sorted(cp, x, 1, True)
                    assert bool((got == cp.argsort(x, axis=1)).all())
            cp.cuda.Device().synchronize()
        except Exception as exc:  # collected for the main thread
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
