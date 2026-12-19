"""The bit-set backend of the resident order-1 maxT floor (``_permutation_null_bits``).

The floor's per-shuffle maxima from the bit-set backend equal the histogram backend's to a few ulps (the same integer contingency tables, ``xlogx`` of counts against ``-p log p`` of frequencies), so the
floor (their quantile) is the same. The production floor (bins x (classes - 1) within the crossover) runs the bit-set backend.
"""

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]


def _floor_inputs(n, nbins, nbins_y, nperm, seed=0):
    """Candidate-major scaled codes (bin ``a`` stored as ``a * nbins_y``), offsets, joint cardinalities, entropies, Miller-Madow biases, H(y) and ``(nperm, n)`` int32 shuffles of a random pool."""
    rng = np.random.default_rng(seed)
    nbins = np.asarray(nbins, dtype=np.int64)
    k = nbins.shape[0]
    x = (rng.random((k, n)) * nbins[:, None]).astype(np.int64)
    x[0, : n // 3] = 0  # a skewed column: occupied bins differ from the nominal count
    y = rng.integers(0, nbins_y, n)
    scaled = (x * nbins_y).ravel().astype(np.int32)
    offsets = np.arange(k + 1, dtype=np.int64) * n
    h_x = np.empty(k)
    mm = np.empty(k)
    for j in range(k):
        c = np.bincount(x[j], minlength=int(nbins[j]))
        p = c[c > 0] / n
        h_x[j] = float(-(p * np.log(p)).sum())
        mm[j] = (p.shape[0] - 1) * (nbins_y - 1) / (2.0 * n)
    py = np.bincount(y, minlength=nbins_y) / n
    py = py[py > 0]
    h_y = float(-(py * np.log(py)).sum())
    perms = np.stack([rng.permutation(y) for _ in range(nperm)]).astype(np.int32)
    return scaled, offsets, nbins * nbins_y, h_x, mm, h_y, perms


@pytest.mark.parametrize(
    "n,nbins,nbins_y",
    [
        (3000, [18] * 40, 2),
        (2999, [5, 9, 18, 2, 12] * 6, 2),  # rows not a multiple of 64, uneven bins
        (4100, [7] * 25, 3),
        (2500, [40, 33, 3, 64] * 5, 2),  # bins over one 32-bin pack tile
    ],
)
def test_bits_backend_matches_histogram_backend(monkeypatch, n, nbins, nbins_y):
    """Per-shuffle maxima of the two backends agree to round-off and their 0.95 quantiles (the floor) are equal, wherever the bit-set backend is forced."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._permutation_null_resident import pooled_gain_floor_perms_cupy

    scaled, offsets, jc, h_x, mm, h_y, perms = _floor_inputs(n, nbins, nbins_y, 61)
    hist = pooled_gain_floor_perms_cupy(scaled, offsets, jc, h_x, mm, h_y, perms, 1.0 / n)
    monkeypatch.setenv("MLFRAME_PERMNULL_BITS", "1")
    bits = pooled_gain_floor_perms_cupy(scaled, offsets, jc, h_x, mm, h_y, cp.asarray(perms), 1.0 / n, nbins_y=nbins_y)
    assert bits.shape == hist.shape == (61,)
    assert np.max(np.abs(bits - hist)) < 1e-12
    assert np.quantile(bits, 0.95) == pytest.approx(np.quantile(hist, 0.95), abs=1e-13)


def test_production_floor_runs_bits_backend(monkeypatch):
    """At the production shape (18 bins, binary target) the floor takes the bit-set backend: the backend is called and its maxima are the ones returned."""
    pytest.importorskip("cupy")
    import mlframe.feature_selection.filters._permutation_null_bits as PNB
    from mlframe.feature_selection.filters._permutation_null_resident import pooled_gain_floor_perms_cupy

    monkeypatch.delenv("MLFRAME_PERMNULL_BITS", raising=False)
    calls = []
    real = PNB.pooled_gain_floor_perms_bits

    def spy(*args, **kwargs):
        """Record the call and run the real backend."""
        calls.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(PNB, "pooled_gain_floor_perms_bits", spy)
    n = 4000
    scaled, offsets, jc, h_x, mm, h_y, perms = _floor_inputs(n, [18] * 30, 2, 40, seed=3)
    out = pooled_gain_floor_perms_cupy(scaled, offsets, jc, h_x, mm, h_y, perms, 1.0 / n, nbins_y=2)
    assert calls == [30]
    monkeypatch.setenv("MLFRAME_PERMNULL_BITS", "0")
    hist = pooled_gain_floor_perms_cupy(scaled, offsets, jc, h_x, mm, h_y, perms, 1.0 / n, nbins_y=2)
    assert calls == [30]  # switched off: the histogram backend ran
    assert np.max(np.abs(out - hist)) < 1e-12


def test_crossover_rule(monkeypatch):
    """The bit-set backend runs up to the measured bins x (classes - 1) crossover, and the switch forces it on or off."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._permutation_null_bits import floor_bits_applies

    monkeypatch.delenv("MLFRAME_PERMNULL_BITS", raising=False)
    assert floor_bits_applies(cp, 18, 2, 30000)
    assert floor_bits_applies(cp, 10, 2, 100000)
    assert not floor_bits_applies(cp, 32, 2, 100000)
    assert not floor_bits_applies(cp, 10, 5, 100000)
    assert not floor_bits_applies(cp, 18, 1, 30000)
    monkeypatch.setenv("MLFRAME_PERMNULL_BITS", "1")
    assert floor_bits_applies(cp, 32, 2, 100000)
    monkeypatch.setenv("MLFRAME_PERMNULL_BITS", "0")
    assert not floor_bits_applies(cp, 18, 2, 30000)


def test_device_codes_are_narrowed():
    """Device-born int32 shuffles are narrowed on the device like host ones (the joint-count kernel's byte path needs one-byte codes on both sides)."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._permutation_null_resident import _narrow_codes

    d = cp.arange(12, dtype=cp.int32).reshape(3, 4)
    small = _narrow_codes(d, 12)
    assert small.dtype == cp.uint8 and bool(cp.array_equal(small, d))
    mid = _narrow_codes(d, 1000)
    assert mid.dtype == cp.uint16 and bool(cp.array_equal(mid, d))
    assert _narrow_codes(d.astype(cp.float32), 12).dtype == cp.float32
    assert _narrow_codes(np.arange(5, dtype=np.int64), 5).dtype == np.uint8
