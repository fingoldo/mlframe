"""iter16: the resident-GPU twin of the maxT permutation-null pooled gain floor is selection-equivalent
to the njit kernel it replaces.

The resident cupy path (``_permutation_null_resident.pooled_gain_floor_perms_cupy``) and the host njit kernel
(``_permutation_null._pooled_gain_floor_perms_njit``) compute the per-shuffle MAX corrected marginal MI from the SAME integer contingency tables; they differ
only in the FP reduction order of the per-cell ``-p*log(p)`` accumulation. This pins their per-shuffle outputs to fp64 round-off (and the 0.95-quantile FLOOR --
the value the caller actually uses -- to full agreement), so the downstream gain-floor selection is unchanged whichever path the KTC crossover picks.
"""

import numpy as np
import pytest

from tests.conftest import _need_cuda

from mlframe.feature_selection.filters._permutation_null import _pooled_gain_floor_perms_njit

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]


_MIN_FREE_VRAM_BYTES = 100 * 1024 * 1024


def _free_vram_bytes() -> int:
    """Free device memory in bytes, 0 when the CUDA runtime cannot be queried."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.memGetInfo()[0])
    except Exception:
        return 0


def _make_inputs(n, ncand, nperm, nbins_x=16, nbins_y=10, seed=0):
    """Make inputs."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, nbins_x, size=(ncand, n)).astype(np.int64)
    y = rng.integers(0, nbins_y, size=n).astype(np.int32)
    scaled_flat = np.concatenate([(x[j] * nbins_y).astype(np.int32) for j in range(ncand)])
    offsets = np.arange(ncand + 1, dtype=np.int64) * n
    joint_card = np.full(ncand, nbins_x * nbins_y, dtype=np.int64)
    inv_n = 1.0 / n
    yc = np.bincount(y, minlength=nbins_y).astype(np.float64)
    py = yc[yc > 0] * inv_n
    h_y = float(-(py * np.log(py)).sum())
    h_x = np.empty(ncand, dtype=np.float64)
    for j in range(ncand):
        xc = np.bincount(x[j], minlength=nbins_x).astype(np.float64)
        px = xc[xc > 0] * inv_n
        h_x[j] = float(-(px * np.log(px)).sum())
    mm_bias = np.full(ncand, (nbins_x - 1) * (nbins_y - 1) / (2.0 * n), dtype=np.float64)
    yp = y.copy()
    y_perms = np.empty((nperm, n), dtype=np.int32)
    for k in range(nperm):
        rng.shuffle(yp)
        y_perms[k] = yp
    return (scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, y_perms, inv_n)


@pytest.mark.parametrize("n,ncand,nperm", [(5000, 8, 25), (8000, 24, 40)])
def test_resident_permnull_floor_selection_equivalent(n, ncand, nperm):
    """Resident permnull floor selection equivalent."""
    pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._permutation_null_resident import pooled_gain_floor_perms_cupy

    args = _make_inputs(n, ncand, nperm)
    m_cpu = _pooled_gain_floor_perms_njit(*args)
    m_gpu = pooled_gain_floor_perms_cupy(*args)
    # per-shuffle maxes agree to fp64 round-off (only the entropy reduction ORDER differs)
    assert np.max(np.abs(m_cpu - m_gpu)) < 1e-12
    # the FLOOR the caller uses (0.95 quantile) is identical to many digits -> selection unchanged
    assert abs(np.quantile(m_cpu, 0.95) - np.quantile(m_gpu, 0.95)) < 1e-12


def test_gpu_device_shuffle_gen_valid_permutations():
    """The device argsort-keys shuffle generator (KTC-gated for big-VRAM hosts) yields, per row, a TRUE permutation of the target codes (identical sorted multiset) and
    distinct rows -- a valid uniform null born on the device and fed resident to the floor with no host gen / no (nperm,n) H2D."""
    cp = pytest.importorskip("cupy")
    if _free_vram_bytes() < _MIN_FREE_VRAM_BYTES:
        pytest.skip("less than 100 MB of free VRAM for the device shuffle-gen probe")
    from mlframe.feature_selection.filters._permutation_null_resident import gen_target_shuffles_cupy

    y = np.random.default_rng(0).integers(0, 7, size=8000).astype(np.int32)
    out = gen_target_shuffles_cupy(y, 32, np.int32, 42)
    assert out is not None, "device shuffle-gen returned None although the device has free VRAM"
    h = cp.asnumpy(out)
    assert h.shape == (32, y.shape[0])
    ys = np.sort(y)
    assert all(np.array_equal(np.sort(h[k]), ys) for k in range(h.shape[0])), "each row must be a permutation of y"
    assert not np.array_equal(h[0], h[1]), "distinct permutations across rows"


def test_floor_refused_by_the_vram_cushion_returns_none_without_tripping_the_breaker(monkeypatch):
    """A refused upload returns None (the caller then runs the exact njit kernel) and does not trip the GPU circuit breaker: a busy card is not a GPU fault."""
    from mlframe.feature_selection.filters import _fe_gpu_vram
    from mlframe.feature_selection.filters import _permutation_null as P
    from mlframe.feature_selection.filters import _permutation_null_resident as R

    rng = np.random.default_rng(5)
    n, ncand, nperm = 4000, 6, 4
    scaled = rng.integers(0, 8, ncand * n).astype(np.int64)
    offsets = np.arange(ncand + 1, dtype=np.int64) * n
    jc = np.full(ncand, 8, dtype=np.int64)
    hx = rng.uniform(0.1, 1.0, ncand)
    mm = np.zeros(ncand)
    yp = rng.integers(0, 3, (nperm, n)).astype(np.int64)
    tripped = []
    monkeypatch.setattr(R, "trip_order1_maxt_gpu_circuit_breaker", lambda: tripped.append(1))
    monkeypatch.setattr(_fe_gpu_vram, "fe_gpu_has_vram_cushion", lambda *args, **kwargs: False)
    assert P._resident_floor_maxes(scaled, offsets, jc, hx, mm, 0.5, None, yp, 1.0 / n) is None
    assert not tripped


def test_codes_cross_the_bus_in_the_narrowest_unsigned_type_and_the_floor_is_unchanged(monkeypatch):
    """Joint cardinality 160 sends the scaled codes and the shuffles as bytes, one above 256 as 16-bit words, and the per-shuffle maxes equal the njit kernel in both."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _permutation_null_resident as R

    seen = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the dtype of every host integer matrix that goes up."""
        if isinstance(a, np.ndarray) and a.size > 1000 and a.dtype.kind in "iu":
            seen.append(a.dtype)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    for nbins_x, nbins_y, expect in ((16, 10, np.dtype(np.uint8)), (40, 10, np.dtype(np.uint16))):
        seen.clear()
        args = _make_inputs(4000, 6, 12, nbins_x=nbins_x, nbins_y=nbins_y, seed=3)
        got = R.pooled_gain_floor_perms_cupy(*args)
        assert seen and all(d == expect for d in seen), (nbins_x, seen)
        assert np.max(np.abs(got - _pooled_gain_floor_perms_njit(*args))) < 1e-12
    assert R._narrow_codes(np.arange(300, dtype=np.int32), 300).dtype == np.uint16
    assert R._narrow_codes(np.arange(70000, dtype=np.int64), 70000).dtype == np.int64
    assert R._narrow_codes(np.ones(5, dtype=np.float32), 10).dtype == np.float32


def test_resident_floor_in_candidate_blocks_equals_the_one_pass_floor(monkeypatch):
    """A pool whose codes do not fit the cushion runs on the device in candidate blocks (the shuffles uploaded once): the per-shuffle maxima equal the njit kernel's,
    the admission counts the narrowed upload bytes, not the host int32 ones, and every probe is a sizing probe (the 100000 x 10000 fit's first refusal started the
    shared OOM cooldown, which declined every narrower block and ran the floor on the CPU for 60 s)."""
    pytest.importorskip("cupy")
    import mlframe.feature_selection.filters._fe_gpu_vram as V
    from mlframe.feature_selection.filters import _permutation_null as P

    args = _make_inputs(6000, 20, 30)
    scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, y_perms, inv_n = args
    per_cand_narrow = 6000  # uint8: 16 x 10 joint cells
    asked = []

    def cushion(nbytes, *a, **k):
        """Admit at most five candidates' narrowed codes plus the shuffles, twice over."""
        assert k.get("sizing") is True  # a search for the widest block: a refusal must not start the shared OOM cooldown
        asked.append(int(nbytes))
        return nbytes <= 2 * (5 * per_cand_narrow + y_perms.size)

    monkeypatch.setattr(V, "fe_gpu_has_vram_cushion", cushion)
    got = P._resident_floor_maxes(scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, None, y_perms, inv_n)
    assert got is not None
    assert asked[0] == 2 * (20 * per_cand_narrow + y_perms.size)
    assert np.max(np.abs(got - _pooled_gain_floor_perms_njit(*args))) < 1e-12
