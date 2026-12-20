"""``_scrub`` (cast, then every non-finite value to 0.0) in one compiled pass gives the bits of the numpy form it replaced, for every dtype pair and shape it is called with."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _usability_greedy_steps as ugs


def _numpy_scrub(v, dtype):
    """The numpy form: cast, then ``where(isfinite, a, 0)``."""
    with np.errstate(over="ignore"):
        a = np.asarray(v, dtype=dtype)
    return np.where(np.isfinite(a), a, 0)


def _inputs(rng):
    """Float columns with NaN, both infinities, -0.0 and values a narrowing cast overflows; integer columns past float32's exact range; 2-D and strided views."""
    out = []
    for src in (np.float32, np.float64):
        v = (rng.standard_normal(5003) * 1e30).astype(src)
        v[::97], v[::89], v[::83], v[7] = np.nan, np.inf, -np.inf, -0.0
        v[5] = np.finfo(src).max
        out += [v, v[::3], v.reshape(-1)[:5000].reshape(50, 100)]
    for src in (np.int64, np.int32, np.uint64, np.int8):
        info = np.iinfo(src)
        out.append(rng.integers(info.min, info.max, 4001, dtype=src, endpoint=True))
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_scrub_gives_the_numpy_bits(dtype):
    """Same dtype, same shape, same bytes as the numpy form for every input."""
    rng = np.random.default_rng(0)
    for v in _inputs(rng):
        want, got = _numpy_scrub(v, dtype), ugs._scrub(v, dtype)
        assert got.dtype == want.dtype and got.shape == want.shape, (v.dtype, v.shape)
        assert np.array_equal(np.ascontiguousarray(got).view(np.uint8), np.ascontiguousarray(want).view(np.uint8)), (v.dtype, v.shape, dtype)


def test_fused_scrub_ran_and_other_inputs_keep_the_numpy_form(monkeypatch):
    """A numeric column goes through the compiled pass; a bool column, a scalar and an empty column keep the numpy form and its results."""
    calls: list = []
    real = ugs._scrub_njit
    monkeypatch.setattr(ugs, "_scrub_njit", lambda a, out: (calls.append(a.dtype), real(a, out))[1])
    ugs._scrub(np.array([1.0, np.nan], dtype=np.float32))
    assert calls == [np.dtype(np.float32)]
    for v in (np.array([True, False]), np.float64(np.inf), np.empty(0)):
        assert np.array_equal(ugs._scrub(v), _numpy_scrub(v, np.float64))
    assert len(calls) == 1
