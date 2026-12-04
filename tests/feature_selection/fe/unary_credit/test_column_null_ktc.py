"""The host and the device column draws of the credit test share one sign stream, and the untuned chooser keeps the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _column_null_ktc as K


def test_host_sign_matrix_has_the_card_sign_stream_for_a_seed():
    """The host reproduces the device ``signed_draws`` signs bit for bit, so both sides score the same sign matrix."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters._unary_credit_stats_gpu import _modules

    n, k, seed = 1000, 16, 12345
    gen = _modules(cp, "double")[0]
    out = cp.empty((k, n), dtype=cp.float64)
    rd = cp.ones(n, dtype=cp.float64)
    threads = 256
    blocks = (n * k + threads - 1) // threads
    gen((blocks,), (threads,), (rd, np.int64(n), np.int64(k), np.uint64(seed), out))
    device_signs = cp.asnumpy(out).T
    np.testing.assert_array_equal(K.host_sign_matrix(n, k, seed), device_signs)


def test_host_and_device_column_draws_agree_on_the_same_seed():
    """Max over the gated forms and the omnibus of one batch match between the host and the device for the same seed, within float32."""
    pytest.importorskip("cupy")
    inputs = K._make_draw_inputs({"n_samples": 14000})
    host = K._host_column_draws(*inputs)
    device = K._device_column_draws(*inputs)
    np.testing.assert_allclose(device, host, rtol=1e-4, atol=1e-9)


def test_untuned_rule_keeps_the_host_draw():
    """Without a sweep on this host the chooser answers the host at every work size."""
    for n_samples in (1, 14000, 280000, 10**9):
        assert K._draw_fallback_choice(n_samples) == "host"


def test_sweep_axis_is_the_chooser_work_for_the_fixed_form_count():
    """The sweep axis is rows x candidate forms, so each sweep cell maps back to an integer row count for the inputs."""
    assert K._SWEEP_WORK
    for work in K._SWEEP_WORK:
        assert work % K._CANDIDATE_FORMS == 0
