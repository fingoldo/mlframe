"""Twin kernels that take a whole operand cut it into row, column or pair blocks (``_device_blocks.item_blocks``): with the byte cap at one byte every block holds one item, and the answer equals the single-block answer."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except Exception:  # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

PKG = "mlframe.feature_selection.filters."


def _mod(name):
    """Mod."""
    return importlib.import_module(PKG + name)


def _both(monkeypatch, module, fn, *args, **kw):
    """``(whole, blocked)``: the function with the default cap and with the cap at one byte."""
    m = _mod(module)
    whole = getattr(m, fn)(*args, **kw)
    monkeypatch.setattr(m, "_BLOCK_BYTES", 1)
    blocked = getattr(m, fn)(*args, **kw)
    return whole, blocked


def _host(x):
    """Host."""
    return x.get() if hasattr(x, "get") else np.asarray(x)


def test_col_min_max_blocks(monkeypatch):
    """Check that col min max blocks."""
    rng = np.random.default_rng(0)
    codes = rng.integers(-5, 40, size=(500, 7)).astype(np.int64)
    whole, blocked = _both(monkeypatch, "_batch_pair_mi_cuda_shared_fused_twin_gpu", "col_min_max_dev", codes)
    assert np.array_equal(whole[0], codes.min(axis=0)) and np.array_equal(whole[1], codes.max(axis=0))
    assert np.array_equal(whole[0], blocked[0]) and np.array_equal(whole[1], blocked[1])


def test_abs_col_corr_blocks(monkeypatch):
    """Check that abs col corr blocks."""
    rng = np.random.default_rng(1)
    M, v = rng.standard_normal((400, 9)), rng.standard_normal(400)
    whole, blocked = _both(monkeypatch, "_fe_interaction_prerank_twin_gpu", "abs_col_corr_dev", M, v)
    assert np.allclose(_host(whole), np.abs(np.corrcoef(M.T, v)[-1, :-1]), atol=1e-9)
    assert np.array_equal(_host(whole), _host(blocked))


def test_ordinal_pattern_blocks(monkeypatch):
    """Check that ordinal pattern blocks."""
    X = np.random.default_rng(2).standard_normal((300, 4))
    whole, blocked = _both(monkeypatch, "_ordinal_pattern_fe_twin_gpu", "ordinal_pattern_ids_gpu", X)
    assert np.array_equal(whole, blocked, equal_nan=True)


def test_mahalanobis_blocks(monkeypatch):
    """Check that mahalanobis blocks."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((300, 3))
    S = np.linalg.inv(np.cov(X.T))
    whole, blocked = _both(monkeypatch, "_mahalanobis_density_fe_twin_gpu", "mahalanobis_scores_dev", X, X.mean(axis=0), S)
    assert np.array_equal(whole, blocked)


def test_rff_blocks(monkeypatch):
    """Check that rff blocks."""
    rng = np.random.default_rng(4)
    X, W, b = rng.standard_normal((250, 3)), rng.standard_normal((3, 5)), rng.uniform(0, 6.28, 5)
    whole, blocked = _both(monkeypatch, "_random_fourier_features_fe_twin_gpu", "apply_rff_params_gpu", X, W, b, 1.5)
    assert whole.shape == (250, 5) and np.array_equal(whole, blocked)


def test_standardised_block_blocks(monkeypatch):
    """Check that standardised block blocks."""
    rng = np.random.default_rng(5)
    A = rng.standard_normal((200, 6))
    A[3, 2] = np.nan
    whole, blocked = _both(monkeypatch, "_row_stat_fe_twin_gpu", "standardised_block_gpu", A, A[~np.isnan(A).any(axis=1)].mean(axis=0), A[~np.isnan(A).any(axis=1)].std(axis=0))
    assert whole.shape == (6, 200) and np.array_equal(whole, blocked)


def test_gate_mask_blocks(monkeypatch):
    """Check that gate mask blocks."""
    rng = np.random.default_rng(6)
    cv, av, taus = rng.standard_normal(300), rng.standard_normal(300), np.array([-0.5, 0.0, 0.7])
    whole, blocked = _both(monkeypatch, "_conditional_gate_kernels_twin_gpu", "gate_mask_dev", cv, av, taus)
    assert np.array_equal(whole, np.where(cv[:, None] > taus[None, :], av[:, None], 0.0))
    assert np.array_equal(whole, blocked)


def test_cluster_aggregate_blocks(monkeypatch):
    """Check that cluster aggregate blocks."""
    rng = np.random.default_rng(7)
    cols = [rng.standard_normal(250) for _ in range(3)]
    args = (cols, np.zeros(3), np.ones(3), np.array([1.0, -1.0, 1.0]), np.array([0.5, 0.3, 0.2]))
    whole, blocked = _both(monkeypatch, "_orthogonal_cluster_basis_fe_twin_gpu", "cluster_linear_aggregate_dev", *args)
    assert np.array_equal(_host(whole), _host(blocked))


def test_bitpack_blocks(monkeypatch):
    """Check that bitpack blocks."""
    arr = (np.random.default_rng(8).random((300, 5)) < 0.3).astype(np.uint8)
    whole, blocked = _both(monkeypatch, "_missingness_fe_twin_gpu", "bitpack_rows_dev", arr)
    assert np.array_equal(whole, (arr.astype(np.int64) << np.arange(5)).sum(axis=1))
    assert np.array_equal(whole, blocked)


def test_pair_synergy_blocks(monkeypatch):
    """Check that pair synergy blocks."""
    rng = np.random.default_rng(9)
    wa, wb, y = rng.standard_normal((6, 200)), rng.standard_normal((6, 200)), rng.standard_normal(200)
    whole, blocked = _both(monkeypatch, "_pairs_setup_corr_twin_gpu", "pair_synergy_corr_dev", wa, wb, y)
    assert whole.shape == (6, 3) and np.array_equal(whole, blocked)


def test_meta_scorer_columns_blocks(monkeypatch):
    """Check that meta scorer columns blocks."""
    rng = np.random.default_rng(10)
    A, b = rng.standard_normal((150, 6)), rng.standard_normal(150)
    whole, blocked = _both(monkeypatch, "_orthogonal_meta_scorer_fe_twin_gpu", "pearson_columns_dev", A, b)
    assert np.array_equal(whole, blocked) and whole.shape == (6,)
    whole, blocked = _both(monkeypatch, "_orthogonal_meta_scorer_fe_twin_gpu", "dcor_proxy_columns_dev", A, b)
    assert np.array_equal(whole, blocked) and whole.shape == (6,)


def test_duplicate_operand_rank_corr_blocks(monkeypatch):
    """Check that duplicate operand rank corr blocks."""
    rng = np.random.default_rng(11)
    pairs = [(rng.standard_normal(120), rng.standard_normal(120)) for _ in range(5)]
    whole, blocked = _both(monkeypatch, "_fe_auto_escalation_corr_twin_gpu", "duplicate_operand_rank_corr_dev", pairs)
    assert whole.shape == (5,) and np.array_equal(whole, blocked, equal_nan=True)


def test_nonfinite_scores_blocks(monkeypatch):
    """Check that nonfinite scores blocks."""
    rng = np.random.default_rng(12)
    cols = [rng.standard_normal(150) for _ in range(4)]
    cols[1][5] = np.nan
    y = rng.standard_normal(150)
    whole, blocked = _both(monkeypatch, "_orthogonal_meta_scorer_nonfinite_twin_gpu", "nonfinite_column_scores_dev", cols, y)
    # a one-column block pads to its own row count, so the reduction tree differs from the whole matrix: equal to rounding, not bit for bit
    assert whole.shape == (4, 2)
    np.testing.assert_allclose(blocked, whole, rtol=1e-12, atol=1e-14)


def test_gate_from_mi_blocks(monkeypatch):
    """Check that gate from mi blocks."""
    rng = np.random.default_rng(13)
    om, pm = rng.random(8) * 0.1, rng.random((20, 8)) * 0.1
    whole, blocked = _both(monkeypatch, "_batch_mi_noise_gate_kernels_twin_gpu", "gate_from_mi_dev", om, pm, 20, 3)
    expect = np.where((pm >= om[None, :]).sum(axis=0) >= 3, 0.0, om)
    assert np.allclose(whole, expect) and np.array_equal(whole, blocked)


def test_occupied_cells_wide_matrix_reads_only_the_folded_columns():
    """Check that occupied cells wide matrix reads only the folded columns."""
    m = _mod("_confirm_predictor_engineered_twin_gpu")
    rng = np.random.default_rng(14)
    fd = rng.integers(0, 4, size=(400, 30)).astype(np.int32)
    base = rng.integers(0, 3, size=400).astype(np.int64)
    got = m.occupied_cells_dev(base, fd, np.array([7, 21]), np.full(30, 4, dtype=np.int64), 3 * 4 * 4)
    want = len({(int(b), int(x), int(y)) for b, x, y in zip(base, fd[:, 7], fd[:, 21])})
    assert got == want


def test_code_range_multi_block_equals_numpy():
    """Check that code range multi block equals numpy."""
    m = _mod("_fe_batched_mi_guards_twin_gpu")
    codes = np.random.default_rng(15).integers(-7, 90000, size=300_001).astype(np.int64)
    assert m.code_range_dev(codes) == (int(codes.min()), int(codes.max()))
    assert m.code_range_dev(codes[:5]) == (int(codes[:5].min()), int(codes[:5].max()))


def test_centered_moments_multi_block_equals_numpy():
    """Check that centered moments multi block equals numpy."""
    m = _mod("_binned_numeric_agg_fe_twin_gpu")
    x = np.random.default_rng(16).standard_normal(200_000) * 3 + 1
    mean, m2, m3, m4 = m.centered_moments_dev(x)
    d = x - x.mean()
    assert np.isclose(mean, x.mean(), rtol=1e-12)
    assert np.isclose(m2, (d**2).sum(), rtol=1e-9) and np.isclose(m3, (d**3).sum(), rtol=1e-6, atol=1e-6) and np.isclose(m4, (d**4).sum(), rtol=1e-9)
    small = m.centered_moments_dev(x[:1000])
    assert np.isclose(small[1], ((x[:1000] - x[:1000].mean()) ** 2).sum(), rtol=1e-9)


def test_abs_pearson_multi_block_equals_numpy():
    """Check that abs pearson multi block equals numpy."""
    m = _mod("_fe_usability_signal_twin_gpu")
    rng = np.random.default_rng(17)
    y = rng.standard_normal(150_000)
    v = 0.4 * y + rng.standard_normal(150_000)
    v[::97] = np.nan
    ok = np.isfinite(v)
    assert np.isclose(m.abs_pearson_dev(y, v), abs(np.corrcoef(y[ok], v[ok])[0, 1]), rtol=1e-9)
    assert m.abs_pearson_dev(np.ones(100_000), v[:100_000]) == 0.0


def test_ols_solve_row_blocks(monkeypatch):
    """Check that ols solve row blocks."""
    rng = np.random.default_rng(18)
    A, B = rng.standard_normal((500, 4)), rng.standard_normal(500)
    m = _mod("_residual_rescue_fe_twin_gpu")
    whole = m.ols_solve_dev(A, B)
    monkeypatch.setattr(m, "_BLOCK_BYTES", 1)
    blocked = m.ols_solve_dev(A, B)
    assert np.allclose(whole, np.linalg.lstsq(A, B, rcond=None)[0], atol=1e-9) and np.allclose(whole, blocked, atol=1e-10)
