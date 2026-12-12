"""The NumPy twin of the v3 kernel's observed-MI column pass gives the loop's dense codes, frequencies, ``kx`` and MI exactly, and rejects an out-of-range code the same way."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters.info_theory import _batch_kernels_v3 as v3


def _loop():
    """The loop body of ``_observed_column``: the dispatcher's ``py_func`` when compiled, the saved original when the module bound the twin in its place."""
    return v3._observed_column.py_func if hasattr(v3._observed_column, "py_func") else v3._observed_column_loop


def _buffers(k_cols: int, n: int, max_bins: int):
    """Fresh output buffers of the kernel."""
    return np.zeros((k_cols, n), dtype=np.int16), np.zeros((k_cols, max_bins), dtype=np.float64), np.zeros(k_cols, dtype=np.int64), np.zeros(k_cols, dtype=np.float64)


@pytest.mark.parametrize("use_su", [False, True])
@pytest.mark.parametrize("nb_k, k_y", [(2, 2), (7, 3), (40, 4)])
def test_twin_equals_the_loop(nb_k, k_y, use_su):
    """Codes that leave some of the ``nb_k`` values unused (the dense renumbering must skip them) give identical outputs, bit for bit."""
    rng = np.random.default_rng(nb_k * 10 + k_y)
    n = 500
    disc_t = rng.choice(np.arange(0, nb_k, 2 if nb_k > 2 else 1), size=(3, n)).astype(np.int8)  # every other code never occurs
    classes_y = rng.integers(0, k_y, n).astype(np.int64)
    freqs_y = np.bincount(classes_y, minlength=k_y) / n
    ref_out, got_out = _buffers(3, n, nb_k), _buffers(3, n, nb_k)
    for k in range(3):
        assert _loop()(disc_t, k, nb_k, classes_y, freqs_y, n, use_su, *ref_out[:2], ref_out[2], ref_out[3]) is True
        assert v3._observed_column_numpy(disc_t, k, nb_k, classes_y, freqs_y, n, use_su, *got_out[:2], got_out[2], got_out[3]) is True
    assert len(ref_out) == len(got_out) >= 4
    for ref, got in zip(ref_out, got_out):
        assert np.array_equal(ref, got)


def test_a_code_outside_the_range_is_rejected_like_the_loop():
    """A code at or above ``nb_k`` (or negative) returns False and writes nothing that the caller reads."""
    n = 50
    classes_y = np.zeros(n, dtype=np.int64)
    freqs_y = np.array([1.0, 0.0])
    for bad in (5, -1):
        disc_t = np.zeros((1, n), dtype=np.int8)
        disc_t[0, 17] = bad
        out = _buffers(1, n, 5)
        assert v3._observed_column_numpy(disc_t, 0, 5, classes_y, freqs_y, n, False, *out[:2], out[2], out[3]) is False
        assert _loop()(disc_t, 0, 5, classes_y, freqs_y, n, False, *_buffers(1, n, 5)[:2], *_buffers(1, n, 5)[2:]) is False
