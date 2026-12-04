"""Fused device honest validated null matches its counter-hash host reference on two seeds; prints the max abs errors, the cut mismatches against the reference,
and the cut differences against the numba-RNG holdout. Launch count per call is printed too."""

from __future__ import annotations

import numpy as np
import pytest
from numba import njit

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters import _mdlp_oos_honest_null_twin_gpu as tw
from mlframe.feature_selection.filters._mdlp_oos_honest_njit import oos_mdlp_cuts_njit


@njit(cache=False)
def _seed_numba(s):
    """Seeds numba's generator, which the host cut search draws its holdout from."""
    np.random.seed(s)


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _fixture(seed: int, n: int = 600, P: int = 3, C: int = 3):
    """Three continuous columns (one with missing values, filled by the median, marked in ``nan_cont``) and one fixed code column."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, size=n).astype(np.int64)
    raw = np.column_stack([
        rng.normal(size=n) + y * 0.8,
        rng.normal(size=n) * 2 + (y == 1) * 1.5,
        np.round(rng.normal(size=n) + y * 0.5, 1),
    ])
    nan_cont = np.zeros((n, 3), dtype=bool)
    miss = rng.choice(n, size=25, replace=False)
    nan_cont[miss, 1] = True
    raw[miss, 1] = np.nan
    med = np.nanmedian(raw[:, 1])
    raw[:, 1] = np.where(np.isnan(raw[:, 1]), med, raw[:, 1])
    fixed = rng.integers(0, 4, size=(n, 1)).astype(np.int64)
    is_cont = np.array([True, True, True, False])
    col_slot = np.array([0, 1, 2, 0], dtype=np.int64)
    fixed_nbins = np.array([0, 0, 0, 4], dtype=np.int64)
    perms = np.stack([rng.permutation(n) for _ in range(P)]).astype(np.int64)
    eval_rows = np.sort(rng.choice(n, size=n // 2, replace=False)).astype(np.int64)
    qf = np.zeros((4, 3))
    qr = np.zeros((4, 9))
    qfl = np.zeros(4, dtype=np.int64)
    qrl = np.zeros(4, dtype=np.int64)
    for j in range(3):
        qf[j] = np.quantile(raw[:, j], [0.25, 0.5, 0.75])
        qr[j] = np.quantile(raw[:, j], np.linspace(0.1, 0.9, 9))
        qfl[j], qrl[j] = 3, 9
    return dict(raw_cont=raw, is_cont=is_cont, fixed_codes=fixed, fixed_nbins=fixed_nbins, y_raw=y, y_codes=y, n_classes_total=C, perms=perms,
                min_split=10, max_depth=4, tol=1e-3, val_min=20, holdout_frac=0.3, q_fallback=qf, q_fallback_len=qfl, q_refine=qr,
                q_refine_len=qrl, eval_rows=eval_rows, col_slot=col_slot, nan_cont=nan_cont)


@pytest.mark.parametrize("seed", [7, 4242])
def test_fused_null_matches_hashed_reference(seed):
    """Fused device honest null matches the counter-hash host reference to within 1e-9 and gives identical cuts; numba-RNG cut differences are printed."""
    _needs_gpu()
    fx = _fixture(seed)
    got = tw.honest_validated_null_columns_fused_dev(seed=seed, **fx)
    assert got is not None
    d_plain, d_corr, d_cuts = got
    h_plain, h_corr, h_cuts = tw.honest_validated_null_columns_hashed_ref(seed=seed, **fx)
    err_plain = float(np.max(np.abs(d_plain - h_plain)))
    err_corr = float(np.max(np.abs(d_corr - h_corr)))
    cut_mismatch = 0
    for b in range(d_cuts.__len__()):
        for j in range(4):
            if not np.array_equal(np.asarray(d_cuts[b][j]), np.asarray(h_cuts[b][j])):
                cut_mismatch += 1
    # cut differences against the numba-RNG holdout of the host (the counter hash is the parity target)
    numba_diff = 0
    raw = fx["raw_cont"]
    for b in range(fx["perms"].shape[0]):
        yr = fx["y_raw"][fx["perms"][b]]
        for j in range(3):
            x = np.ascontiguousarray(raw[:, j])
            _seed_numba(seed + b * 1000003 + j)
            nb_cuts = oos_mdlp_cuts_njit(x, yr, fx["n_classes_total"], fx["min_split"], fx["max_depth"], fx["tol"], fx["val_min"], fx["holdout_frac"])
            if not np.array_equal(np.asarray(nb_cuts), np.asarray(d_cuts[b][j])):
                numba_diff += 1
    print(f"[fused null seed={seed}] launches={tw.LAST_LAUNCHES} max abs plain err={err_plain:.3e} max abs corrected err={err_corr:.3e} "
          f"cut mismatches vs hashed ref={cut_mismatch} cut differences vs numba RNG={numba_diff} of {fx['perms'].shape[0] * 3}")
    assert err_plain <= 1e-9
    assert err_corr <= 1e-9
    assert cut_mismatch == 0


def _tied_fixture(seed: int, n: int = 4_000) -> dict:
    """The fixture with every continuous column rounded to a few values, so the sorted train rows hold tie runs of hundreds of rows (the block-wide path of the tie ordering) and short ones."""
    fx = _fixture(seed, n=n)
    raw = fx["raw_cont"]
    raw[:, 0] = np.round(raw[:, 0], 0)
    raw[:, 2] = np.round(raw[:, 2] * 2.0, 0) / 2.0
    for j in range(3):
        fx["q_fallback"][j] = np.quantile(raw[:, j], [0.25, 0.5, 0.75])
        fx["q_refine"][j] = np.quantile(raw[:, j], np.linspace(0.1, 0.9, 9))
    return fx


@pytest.mark.parametrize("n,tied", [(700, False), (4_000, True)])
def test_tiled_compaction_and_block_tie_order_equal_the_reference_forms(monkeypatch, n, tied):
    """The warp-ballot train-row compaction and the block-wide tie ordering give the plain and corrected null MI and the cuts of the earlier per-thread forms, exactly."""
    _needs_gpu()
    fx = _tied_fixture(11, n) if tied else _fixture(11, n=n)
    new = tw.honest_validated_null_columns_fused_dev(seed=11, **fx)
    real_kernel = tw._kernel
    monkeypatch.setattr(tw, "_kernel", lambda cp, *a, **k: real_kernel(cp, reference=True))
    old = tw.honest_validated_null_columns_fused_dev(seed=11, **fx)
    assert new is not None and old is not None
    np.testing.assert_array_equal(new[0], old[0])
    np.testing.assert_array_equal(new[1], old[1])
    for b in range(len(new[2])):
        for j in range(4):
            np.testing.assert_array_equal(np.asarray(new[2][b][j]), np.asarray(old[2][b][j]))
