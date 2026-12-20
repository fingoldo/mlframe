"""``quantile_bin_batched`` of a float32 block takes one device pass over every column and returns the codes of the compiled / numpy path."""

import numpy as np
import pytest

pytest.importorskip("cupy")


@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
def test_all_device_codes_equal_the_host_codes(monkeypatch, dtype):
    """Distinct-edge, tied-edge and two-valued columns code the same through the device pass and through the host path."""
    from mlframe.feature_selection.filters._orthogonal_shared import quantile_bin_batched

    rng = np.random.default_rng(4)
    n = 20000
    a = rng.standard_normal((n, 40)).astype(np.float32)
    a[:, :12] = np.round(a[:, :12] * 2)
    a[:, 12] = (a[:, 12] > 0).astype(np.float32)
    a[:, 13] = 5.0
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    monkeypatch.setenv("MLFRAME_QUANTILE_BATCH_ALL_DEVICE", "1")
    got = quantile_bin_batched(a, 10, dtype)
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "0")
    ref = quantile_bin_batched(a, 10, dtype)
    assert got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)
