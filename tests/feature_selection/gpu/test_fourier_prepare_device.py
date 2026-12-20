"""The device preparation of the batched Fourier detector gives the members the host preparation gives: same rejections, same split rows, same core span."""

from __future__ import annotations

import logging

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _fourier_batch_gpu as fb
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _fourier_prepare_device as fpd
from mlframe.feature_selection.filters._orthogonal_univariate_fe._fourier_core_cycles import core_span
from mlframe.feature_selection.filters._orthogonal_univariate_fe._fourier_detect_gpu_resident import _host_split_for_detect, detect_fourier_freqs_for_col_gpu

GRID = [round(0.25 * k, 3) for k in range(1, 17)]
PARAMS = dict(min_val_corr=0.15, min_rows=800, max_freqs=4)


def _host_members(jobs, *, min_rows, cap):
    """The host ``_prepare`` of ``detect_fourier_freqs_batch_gpu``, column by column."""
    out = []
    for j, (z01, y, f_grid) in enumerate(jobs):
        z01 = np.asarray(z01, dtype=np.float64).ravel()
        prep = _host_split_for_detect(z01, y, f_grid, min_rows=min_rows, fourier_detect_max_n=cap)
        out.append(None if prep is None else (j, prep[0], prep[1], prep[2], prep[3], prep[4], core_span(z01)))
    return out


def _jobs(n: int, seed: int = 0):
    """Columns of several shapes over two shared targets and one target of another length: uniform, heavy-tailed, rounded (ties), float32 input, a NaN column, a constant column,
    a near-constant column whose range does not settle the constant test, an empty grid and a column shorter than the minimum."""
    r = np.random.default_rng(seed)
    y1, y2 = r.standard_normal(n), r.random(n)
    near_const = np.full(n, 0.5)
    near_const[::7] += 1e-9
    with_nan = r.random(n)
    with_nan[3] = np.nan
    short = r.random(500)
    return [
        (r.random(n), y1, GRID),
        (r.standard_normal(n) ** 3, y1, GRID),
        (np.round(r.random(n), 2), y2, GRID[3:]),
        (r.random(n).astype(np.float32), y2, GRID),
        (with_nan, y1, GRID),
        (np.full(n, 0.25), y2, GRID),
        (near_const, y1, GRID),
        (r.exponential(1.0, n), y2, [0.0, -1.0]),
        (short, short * 2.0 + 0.1, GRID),
        (r.random(n), y2, GRID),
    ]


@pytest.mark.parametrize("n, cap", [(6000, 0), (6001, 0), (9000, 2000), (9001, 2500)])
def test_device_members_equal_host_members(n, cap):
    """Members agree one by one: rejections, grids, split rows (exactly), targets and the core span (exactly, as ``np.quantile`` gives it)."""
    jobs = _jobs(n)
    want = _host_members(jobs, min_rows=800, cap=cap)
    got = fpd.prepare_members_device(cp, jobs, min_rows=800, fourier_detect_max_n=cap)
    assert len(got) == len(want)
    assert sum(m is not None for m in want) >= 5, "too few members survive the guards: the comparison would say little"
    for k, (g, w) in enumerate(zip(got, want)):
        if w is None:
            assert g is None, f"job {k}: the host rejects it, the device keeps it"
            continue
        assert g is not None, f"job {k}: the host keeps it, the device rejects it"
        assert g[0] == w[0] and g[1] == w[1]
        assert isinstance(g[2], cp.ndarray) and isinstance(g[3], cp.ndarray)
        np.testing.assert_array_equal(cp.asnumpy(g[2]), w[2])
        np.testing.assert_array_equal(cp.asnumpy(g[3]), w[3])
        assert g[2].dtype == w[2].dtype
        np.testing.assert_array_equal(g[4], w[4])
        np.testing.assert_array_equal(g[5], w[5])
        assert g[6] == w[6], f"job {k}: span {g[6]!r} against {w[6]!r}"


def test_core_span_from_order_stats_equals_quantile_on_many_sizes():
    """The span rebuilt from four order statistics equals ``core_span`` exactly over row counts that put the virtual index on both sides of the half."""
    r = np.random.default_rng(3)
    for n in [*range(800, 840), 4096, 30001, 99999]:
        z = (r.standard_normal(n) ** 3).astype(np.float32)
        s = np.sort(z)
        p = fpd._quantile_positions(n)
        got = fpd._core_span_from_order_stats(s[[p[0], p[1]]][None, :], s[[p[2], p[3]]][None, :], n)[0]
        assert float(got) == core_span(z), n


def test_detector_uses_the_device_preparation(monkeypatch, caplog):
    """The batch detector takes its members from the device preparation (no host fallback) and gives the single-column detector's lists."""
    calls = []
    real = fpd.prepare_members_device

    def spy(*a, **k):
        """Count the call and prepare on the device."""
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(fpd, "prepare_members_device", spy)
    r = np.random.default_rng(0)
    z = [r.random(6000) for _ in range(3)]
    jobs = [(z[0], np.sin(2 * np.pi * 3.0 * z[0]) + 0.3 * r.standard_normal(6000), GRID), (z[1], r.standard_normal(6000), GRID), (z[2], np.cos(2 * np.pi * 4.25 * z[2]), GRID)]

    def single(zz, y, g):
        """The single-column resident detector with the shared parameters."""
        return detect_fourier_freqs_for_col_gpu(zz, y, f_grid=g, fourier_detect_max_n=0, **PARAMS)

    with caplog.at_level(logging.WARNING):
        got = fb.detect_fourier_freqs_batch_gpu(jobs, single=single, fourier_detect_max_n=0, **PARAMS)
    assert calls == [1]
    assert not any("prepares its columns on the host" in rec.getMessage() for rec in caplog.records), "the device preparation failed and the host one ran"
    assert len(got) == len(jobs) == 3 and any(got)
    for g, j in zip(got, jobs):
        assert g == pytest.approx(single(*j), rel=1e-5, abs=1e-5)


def test_device_failure_falls_back_to_the_host_preparation(monkeypatch, caplog):
    """A device failure in the preparation is logged and the host preparation gives the same lists."""
    r = np.random.default_rng(1)
    z = r.random(6000)
    jobs = [(z, np.sin(2 * np.pi * 3.0 * z) + 0.3 * r.standard_normal(6000), GRID)]

    def single(zz, y, g):
        """The single-column resident detector with the shared parameters."""
        return detect_fourier_freqs_for_col_gpu(zz, y, f_grid=g, fourier_detect_max_n=0, **PARAMS)

    want = fb.detect_fourier_freqs_batch_gpu(jobs, single=single, fourier_detect_max_n=0, **PARAMS)

    def boom(*a, **k):
        """A device failure of the preparation."""
        raise cp.cuda.memory.OutOfMemoryError(1 << 30, 0)

    monkeypatch.setattr(fpd, "prepare_members_device", boom)
    with caplog.at_level(logging.WARNING):
        got = fb.detect_fourier_freqs_batch_gpu(jobs, single=single, fourier_detect_max_n=0, **PARAMS)
    assert got == want and got[0]
    assert any("prepares its columns on the host" in rec.getMessage() for rec in caplog.records)


def test_columns_of_one_target_upload_it_once(monkeypatch):
    """Columns sharing a target take its split from one upload repeated on the device, and give the single-column detector's lists."""
    r = np.random.default_rng(4)
    n = 6000
    z = [r.random(n) for _ in range(4)]
    y = np.sin(2 * np.pi * 3.0 * z[0]) + 0.6 * np.cos(2 * np.pi * 4.25 * z[2]) + 0.3 * r.standard_normal(n)
    jobs = [(zk, y, GRID) for zk in z]
    repeated = []
    real = cp.broadcast_to
    monkeypatch.setattr(cp, "broadcast_to", lambda a, shape: (repeated.append(shape), real(a, shape))[1])

    def single(zz, yy, g):
        """The single-column resident detector with the shared parameters."""
        return detect_fourier_freqs_for_col_gpu(zz, yy, f_grid=g, fourier_detect_max_n=0, **PARAMS)

    got = fb.detect_fourier_freqs_batch_gpu(jobs, single=single, fourier_detect_max_n=0, **PARAMS)
    assert repeated and all(shape[0] == 4 for shape in repeated), repeated
    assert len(got) == len(jobs) == 4 and got[0] and got[2]
    for g, j in zip(got, jobs):
        assert g == pytest.approx(single(*j), rel=1e-5, abs=1e-5)
