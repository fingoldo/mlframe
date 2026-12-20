"""The robust-scale combine and the heavy-tail stats read the double statistics of the quantile select directly and narrow them in the kernel: the values the cast before the launch gave."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


def _stats(rng, k: int):
    """Double MAD / quartile vectors with values that do not survive a round trip through float32, some of them degenerate."""
    mad = rng.random(k) * 1e-3 + 1e-9 * rng.random(k)
    mad[::7] = 0.0
    q25 = rng.standard_normal(k) + 1e-9 * rng.random(k)
    q75 = q25 + rng.random(k) * 2.0
    q75[::11] = q25[::11]
    return mad, q25, q75


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_combine_on_double_statistics_equals_the_cast_form(real):
    """robust_scale_combine reading double statistics equals the same kernel on statistics cast to the value type first, bit for bit."""
    import cupy as cp

    from mlframe.feature_selection.filters import _gpu_resident_basis as b

    rng = np.random.default_rng(3)
    k = 1000
    mad, q25, q75 = (cp.asarray(a) for a in _stats(rng, k))
    real_t = "float" if real == np.float32 else "double"
    direct = cp.empty(k, dtype=real)
    b._get_robust_scale_combine_kernel(cp, real_t, np.float64)(((k + 127) // 128,), (128,), (mad, q25, q75, np.int32(k), direct))
    cast = cp.empty(k, dtype=real)
    b._get_robust_scale_combine_kernel(cp, real_t)(((k + 127) // 128,), (128,), (*(a.astype(real) for a in (mad, q25, q75)), np.int32(k), cast))
    assert np.array_equal(cp.asnumpy(direct), cp.asnumpy(cast))
    assert (cp.asnumpy(direct) == 0).any() and (cp.asnumpy(direct) > 0).any()


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_heavy_tail_on_a_double_median_equals_the_cast_form(real):
    """The heavy-tail verdicts from a double median equal those from the median cast to the value type, and both outcomes occur."""
    import cupy as cp

    from mlframe.feature_selection.filters import _gpu_resident_basis as b

    rng = np.random.default_rng(4)
    n, k = 4000, 96
    host = rng.standard_normal((n, k))
    host[: n // 50, ::2] *= 400.0  # heavy tails in every other column
    M = cp.asarray(host.astype(real))
    med = cp.asarray(np.median(host, axis=0) + 1e-9)
    scale = cp.asarray((np.median(np.abs(host - np.median(host, axis=0)), axis=0) * 1.4826).astype(real))
    direct = cp.empty(k, dtype=cp.int8)
    b._launch_heavy_tail(cp, M, med, scale, n, k, direct)
    cast = cp.empty(k, dtype=cp.int8)
    b._launch_heavy_tail(cp, M, med.astype(real), scale, n, k, cast)
    flags = cp.asnumpy(direct)
    assert np.array_equal(flags, cp.asnumpy(cast))
    assert flags.any() and not flags.all()


def test_batched_heavy_tail_launches_no_statistic_casts(monkeypatch):
    """Under the float32 crit dtype the batched path asks for kernels reading the select's own statistic type and gives the verdicts of the cast form."""
    import cupy as cp

    from mlframe.feature_selection.filters import _gpu_resident_basis as b

    monkeypatch.setattr(b, "crit_float_dtype", lambda: cp.float32)
    asked = []
    real_combine, real_heavy = b._get_robust_scale_combine_kernel, b._get_heavy_tail_stats_tiled_kernel

    def spy_combine(cp_mod, real_t="double", stat=None):
        """Record the requested combine kernel types."""
        asked.append(("combine", real_t, np.dtype(stat)))
        return real_combine(cp_mod, real_t, stat)

    def spy_heavy(cp_mod, real_t="double", stat=None):
        """Record the requested heavy-tail kernel types."""
        asked.append(("heavy", real_t, np.dtype(stat)))
        return real_heavy(cp_mod, real_t, stat)

    monkeypatch.setattr(b, "_get_robust_scale_combine_kernel", spy_combine)
    monkeypatch.setattr(b, "_get_heavy_tail_stats_tiled_kernel", spy_heavy)
    rng = np.random.default_rng(5)
    host = rng.standard_normal((5000, 64)).astype(np.float32)
    host[:60, ::3] *= 500.0
    M = cp.asarray(host)
    got = cp.asnumpy(b._detect_heavy_tail_batched(cp, M))
    q = b._batched_quantiles(cp, M, [0.25, 0.5, 0.75])
    stat_dtype = np.dtype(q.dtype)
    assert stat_dtype == np.float64, "the select writes double statistics: the kernels must read them without a cast"
    assert ("combine", "float", stat_dtype) in asked and ("heavy", "float", stat_dtype) in asked
    # the reference: every statistic cast to float32 before the launch, as the path did before
    mad = b._mad_median(cp, M, q[1])
    scale = cp.empty(64, dtype=cp.float32)
    real_combine(cp, "float")(((64 + 127) // 128,), (128,), (*(a.astype(cp.float32) for a in (mad, q[0], q[2])), np.int32(64), scale))
    want = cp.empty(64, dtype=cp.int8)
    monkeypatch.setattr(b, "_get_heavy_tail_stats_tiled_kernel", real_heavy)
    b._launch_heavy_tail(cp, M, q[1].astype(cp.float32), scale, 5000, 64, want)
    flags = cp.asnumpy(want).astype(bool)
    assert np.array_equal(got, flags)
    assert flags.any() and not flags.all()
