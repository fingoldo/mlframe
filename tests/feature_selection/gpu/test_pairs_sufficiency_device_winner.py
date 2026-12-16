"""The pair sufficiency test scores a device-resident winner on the device: its ranks equal the host's bit for bit, its statistics the host route's to float32 rounding of the moments, and the
verdicts agree."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_sufficiency as S
from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_sufficiency_gpu as G


@pytest.mark.parametrize("n,levels", [(1, 0), (7, 3), (5000, 0), (20000, 40)])
def test_device_ranks_equal_host_ranks(n, levels):
    """Average ranks of tied and untied float32 values, (rank + 0.5) / n as float32: the same bits as ``_rank01``."""
    rng = np.random.default_rng(n + levels)
    x = (rng.integers(0, levels, n) if levels else rng.standard_normal(n)).astype(np.float32)
    got = cp.asnumpy(G.device_rank01(cp, cp.asarray(x)))
    np.testing.assert_array_equal(got, S._rank01(x))


def test_device_ranks_decline_non_finite():
    """A NaN in the column: ``None`` (the host form replaces it by the median; the caller takes the host route)."""
    x = cp.asarray(np.array([1.0, np.nan, 2.0], dtype=np.float32))
    assert G.device_rank01(cp, x) is None


def _pair(n, seed, kind):
    """A winner, its two operands and a continuous target: an exact product summary, a degraded one, or an additive pair."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0.1, 1.1, n), rng.uniform(0.1, 1.1, n)
    y = a * b + 0.05 * rng.standard_normal(n) if kind != "additive" else a + b + 0.05 * rng.standard_normal(n)
    winner = a * b if kind == "exact" else (np.round(a * b * 4) / 4 if kind == "degraded" else a * b)
    return winner.astype(np.float32), a.astype(np.float32), b.astype(np.float32), y


@pytest.mark.parametrize("n", [3000, 30000])
@pytest.mark.parametrize("kind", ["exact", "degraded", "additive"])
def test_device_statistics_match_the_host_route(n, kind):
    """Below and above the row cap (a subsample): every statistic within float32 rounding of the host route, and the same verdict."""
    winner, a, b, y = _pair(n, 3, kind)
    host = S.pair_regression_stats(winner, a, b, y)
    dev = S.pair_regression_stats(lambda: pytest.fail("the host winner was read"), a, b, y, winner_device=cp.asarray(winner))
    assert host.keys() == dev.keys()
    for key in ("skill_g", "r2_g", "skill_add", "skill_ten", "t_add_vs_ten"):
        assert dev[key] == pytest.approx(host[key], rel=1e-5, abs=1e-6), key
    assert dev["t_g_vs_ten"] == pytest.approx(host["t_g_vs_ten"], rel=1e-4, abs=1e-3)
    assert S.interaction_verdict(dev)[0] == S.interaction_verdict(host)[0]


def test_device_moments_are_deterministic():
    """Two calls give the same bits (the moments add in a fixed order)."""
    winner, a, b, y = _pair(8000, 5, "exact")
    first = S.pair_regression_stats(None, a, b, y, winner_device=cp.asarray(winner))
    second = S.pair_regression_stats(None, a, b, y, winner_device=cp.asarray(winner))
    assert first == second


def test_device_failure_reads_the_host_winner(monkeypatch):
    """When the device route fails, the lazy host winner is read and the host statistics are returned."""
    winner, a, b, y = _pair(3000, 7, "exact")
    monkeypatch.setattr(G, "g_errors_device", lambda *a_, **k_: (_ for _ in ()).throw(RuntimeError("boom")))
    read = []

    def host_winner():
        """Record the host read."""
        read.append(1)
        return winner

    got = S.pair_regression_stats(host_winner, a, b, y, winner_device=cp.asarray(winner))
    assert read == [1]
    assert got == S.pair_regression_stats(winner, a, b, y)


@pytest.fixture(autouse=True)
def _fresh_shared_rows(monkeypatch):
    """Each test starts with an empty memo of the shared target / fold uploads."""
    monkeypatch.setattr(G, "_SHARED", [])


def test_shared_rows_upload_once_per_content():
    """Two pairs over the same target rows and folds reuse one upload; a different target adds a second entry."""
    winner, a, b, y = _pair(3000, 11, "exact")
    S.pair_regression_stats(None, a, b, y, winner_device=cp.asarray(winner))
    first = list(G._SHARED)
    S.pair_regression_stats(None, b, a, y, winner_device=cp.asarray(winner[::-1].copy()))
    assert len(G._SHARED) == 1 and G._SHARED[0][1] is first[0][1]
    S.pair_regression_stats(None, a, b, y + np.random.default_rng(1).standard_normal(y.size), winner_device=cp.asarray(winner))
    assert len(G._SHARED) == 2


def test_a_failed_device_factorisation_declines():
    """A held-out system that is not positive definite (a negative ridge here) makes the device route decline, as the host falls back to LU; a sound one answers."""
    rng = np.random.default_rng(7)
    n = 4000
    u = G.device_rank01(cp, cp.asarray(rng.standard_normal(n).astype(np.float32)))
    y = rng.standard_normal(n).astype(np.float32)
    folds = (np.arange(n) % S.FOLDS).astype(np.int8)
    ten = np.abs(rng.standard_normal(n))
    assert G.g_errors_device(cp, u, y, folds, ten, S.HATS_1D, S.FOLDS, -1e3) is None
    assert G.g_errors_device(cp, u, y, folds, ten, S.HATS_1D, S.FOLDS, S.RIDGE) is not None


def _fold_moments(n: int, k: int, seed: int):
    """The device fold moments of a random pair, as g_errors_device builds them."""
    rng = np.random.default_rng(seed)
    u = G.device_rank01(cp, cp.asarray(rng.standard_normal(n).astype(np.float32)))
    y = cp.asarray(rng.standard_normal(n).astype(np.float32))
    fold = cp.asarray((np.arange(n) % S.FOLDS).astype(np.int8))
    mod = G._MODULE.get(cp)
    stride = 2 + 4 * k
    width = S.FOLDS * stride
    seg_len = min(G._MAX_SEG_LEN, -(-n // G._SEGMENTS))
    segments = -(-n // seg_len)
    partial = cp.empty((segments, width), dtype=cp.float64)
    mod.get_function("hat_fold_moments")((segments,), (S.FOLDS * k,), (u, y, fold, np.int32(n), np.int32(seg_len), np.int32(k), np.int32(S.FOLDS), partial), shared_mem=seg_len * 13)
    moments = cp.empty(width, dtype=cp.float64)
    mod.get_function("hat_fold_moments_sum")(((width + 127) // 128,), (128,), (partial, np.int32(segments), np.int32(width), moments))
    return mod, moments


@pytest.mark.parametrize("k, seed", [(S.HATS_1D, 0), (S.HATS_1D, 1), (5, 2), (31, 3)])
def test_the_arrowhead_solve_equals_the_dense_one(k, seed):
    """The O(k) arrowhead factorisation (the default) gives the dense Cholesky's weights to rounding, and both flag a system that is not positive definite."""
    n = 6000
    mod, moments = _fold_moments(n, k, seed)
    out = {}
    for name in ("hat_fold_solve", "hat_fold_solve_arrow"):
        for penalty in (S.RIDGE * n / (k + 1), -1e6):
            w = cp.zeros((S.FOLDS, k + 1), dtype=cp.float64)
            flag = cp.zeros(6, dtype=cp.float64)
            if name == "hat_fold_solve":
                mod.get_function(name)((1,), (S.FOLDS,), (moments, np.int32(k), np.int32(S.FOLDS), np.float64(penalty), w, flag))
            else:
                stride = 2 + 4 * k
                mod.get_function(name)((1,), (128,), (moments, np.int32(k), np.int32(S.FOLDS), np.float64(penalty), w, flag), shared_mem=(stride + 4 * k * S.FOLDS) * 8)
            out[(name, penalty > 0)] = (cp.asnumpy(w), float(flag[4]))
    np.testing.assert_allclose(out[("hat_fold_solve_arrow", True)][0], out[("hat_fold_solve", True)][0], rtol=1e-9, atol=1e-12)
    assert out[("hat_fold_solve_arrow", True)][1] == out[("hat_fold_solve", True)][1] == 0.0
    assert out[("hat_fold_solve_arrow", False)][1] == out[("hat_fold_solve", False)][1] == 1.0
