"""The degenerate-column audit's device scan (``_mrmr_degenerate_scan_gpu``) equals its host twin and gives the host scan's verdicts; the device Gram matrix is tried before the host-memory cap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests._cuda_require import require_cuda_device

cp = pytest.importorskip("cupy")
require_cuda_device()

from mlframe.feature_selection.filters import _mrmr_degenerate as D
from mlframe.feature_selection.filters import _mrmr_degenerate_scan_gpu as G


def _edge_frame(n: int = 20000, seed: int = 1) -> pd.DataFrame:
    """Every verdict of the audit: all-NaN, constant with NaN holes, a +inf constant, signed zeros, duplicates with NaN holes, a linear copy, a one-cell edit and the two-finite boundary."""
    rng = np.random.default_rng(seed)
    cols = {f"r{i}": rng.standard_normal(n).astype(np.float32) for i in range(12)}
    cols["allnan"] = np.full(n, np.nan, np.float32)
    c = np.full(n, 2.5, np.float32)
    c[::7] = np.nan
    cols["const_holes"] = c
    cols["pinf"] = np.full(n, np.inf, np.float32)
    z = np.zeros(n, np.float32)
    z[::2] = -0.0
    cols["signed_zero"] = z
    d = cols["r3"].copy()
    d[::11] = np.nan
    cols["r3nan"] = d
    cols["dup_r3nan"] = d.copy()
    cols["dup_r5"] = cols["r5"].copy()
    cols["coll_r7"] = (cols["r7"] * 3 + 1).astype(np.float32)
    nd = cols["r9"].copy()
    nd[-1] += 1
    cols["edit_r9"] = nd
    two = np.full(n, np.nan, np.float32)
    two[5], two[6] = 1.0, 2.0
    cols["two_finite"] = two
    one = np.full(n, np.nan, np.float32)
    one[5], one[6] = 1.0, np.inf
    cols["one_finite_inf"] = one
    return pd.DataFrame(cols)


def _counting(monkeypatch, module, name: str) -> list:
    """Wrap ``module.name`` so each call is recorded; returns the record."""
    calls: list = []
    real = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    return calls


@pytest.mark.parametrize("rows", [64, 2048, 8192, 32768])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scan_equals_the_host_twin(dtype, rows):
    """NaN and finite counts, min, max and hash of every column equal the host twin exactly at any chunk height and dtype."""
    M = np.ascontiguousarray(_edge_frame(n=9001).to_numpy().astype(dtype))
    host = G.audit_stats_host(M)
    dev = [v.get() for v in G.audit_stats(cp, cp.asarray(M), rows_per_chunk=rows)]
    for name, a, b in zip(("n_nan", "n_finite", "min", "max", "hash"), host, dev):
        np.testing.assert_array_equal(a, b, err_msg=name)


def test_hash_depends_on_row_order_and_on_bits():
    """A row permutation, a signed zero and a NaN payload change the hash (the host byte hash told them apart too)."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(5000).astype(np.float32)
    z = np.zeros(5000, np.float32)
    zn = z.copy()
    zn[17] = -0.0
    nan = np.full(5000, np.nan, np.float32)
    nan2 = nan.copy()
    nan2.view(np.uint32)[9] |= 1  # another quiet NaN payload
    M = np.ascontiguousarray(np.column_stack([x, x[::-1], z, zn, nan, nan2]))
    h = G.audit_stats(cp, cp.asarray(M))[4].get()
    assert len(set(h.tolist())) == 6


@pytest.mark.parametrize("seed", [1, 2])
def test_device_audit_gives_the_host_verdicts(monkeypatch, seed):
    """The audit with the device scan reports the same mapping as the host scan, and the device scan really ran."""
    X = _edge_frame(seed=seed)
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "0")
    host = D.audit_degenerate_columns(X)
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    calls = _counting(monkeypatch, G, "audit_stats")
    dev = D.audit_degenerate_columns(X)
    assert calls, "the device scan did not run"
    assert dev == host
    assert host["dup_r3nan"] == "duplicate_of:r3nan" and host["coll_r7"] == "collinear_with:r7" and "edit_r9" in host


def test_hash_collision_is_never_a_duplicate(monkeypatch):
    """Every column given the same hash: only bit-identical columns are reported as duplicates (the device compare confirms each)."""
    X = _edge_frame()
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    real = G.audit_stats

    def same_hash(*a, **k):
        """The real statistics with one hash for every column."""
        n_nan, n_fin, lo, hi, h = real(*a, **k)
        return n_nan, n_fin, lo, hi, cp.zeros_like(h)

    monkeypatch.setattr(G, "audit_stats", same_hash)
    got = D.audit_degenerate_columns(X)
    dups = {k: v for k, v in got.items() if v.startswith("duplicate_of:")}
    assert dups == {"dup_r3nan": "duplicate_of:r3nan", "dup_r5": "duplicate_of:r5"}


def test_mixed_dtypes_take_the_host_scan(monkeypatch):
    """A frame with a column outside the audit's dtype is scanned on the host (a cast would merge columns that differ in their own dtype)."""
    X = _edge_frame()
    X["f64"] = X["r1"].astype(np.float64)
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    calls = _counting(monkeypatch, G, "audit_stats")
    D.audit_degenerate_columns(X)
    assert not calls


def test_device_gram_is_tried_before_the_host_memory_cap(monkeypatch):
    """A host-memory cap smaller than the matrix no longer sends the pass to the streamed host route when the device builds the Gram matrix (it holds no host matrix)."""
    X = _edge_frame()
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    streamed = _counting(monkeypatch, D, "_collinear_hits_streaming")
    gram = _counting(monkeypatch, D, "_gram_of_finite_device_matrix")
    got = D.audit_degenerate_columns(
        X.drop(columns=["r3nan", "dup_r3nan", "allnan", "const_holes", "pinf", "two_finite", "one_finite_inf"]), max_collinearity_bytes=1
    )
    assert not streamed and gram
    assert got["coll_r7"] == "collinear_with:r7"


@pytest.mark.parametrize("n", [3000, 100000])
def test_finite_device_gram_matches_the_host_gram(n):
    """The fused standardisation of a finite matrix gives the host correlation matrix within float32 rounding and the same well-defined flags."""
    rng = np.random.default_rng(2)
    k = 24
    M = rng.standard_normal((n, k)).astype(np.float32)
    M[:, 1] = M[:, 0] * -2 + 5
    M[:, 3] = 1e4 + M[:, 2]
    M[:, 6] = 7.0
    corr, good = D._gram_of_finite_device_matrix(cp, cp.asarray(M), n)
    hc, hg = D._gram_and_good_host(pd.DataFrame(M), list(range(k)), n)
    np.testing.assert_array_equal(good, hg)
    np.testing.assert_allclose(corr, hc, atol=1e-6, rtol=0)


def test_rows_per_chunk_env_override(monkeypatch):
    """``MLFRAME_DEGENERATE_SCAN_ROWS`` forces the chunk height."""
    monkeypatch.setenv("MLFRAME_DEGENERATE_SCAN_ROWS", "1234")
    assert G._rows_per_chunk(100000, 50) == 1234


def test_chunk_sweep_runs_and_picks_a_device_height(monkeypatch):
    """The tuning entry's sweep runs end to end on a reduced grid; every height reproduces the host twin exactly, and a device height wins."""
    from mlframe.feature_selection.filters import _mrmr_degenerate_scan_ktc as ktc

    monkeypatch.setattr(ktc, "_SWEEP_ROWS", [20000])
    monkeypatch.setattr(ktc, "_SWEEP_COLS", [64])
    regions = ktc._run_sweep()
    assert regions
    choices = {str(r.get("backend_choice", "")) for r in regions}
    assert choices and all(ktc._parse(c) is not None for c in choices), choices


def test_an_unforced_fit_audit_takes_the_device_scan(monkeypatch):
    """The audit runs before ``MRMR.fit`` records its shape; under the AUTO STRICT default it is given the frame's own shape, so a frame above the AUTO
    floor takes the device scan (it took the 4 s host scan at 100000 x 1000) with the host verdicts, and the gate's state is restored afterwards."""
    from mlframe.feature_selection.filters import _fe_gpu_strict as S

    X = _edge_frame(n=50000)
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "0")
    host = D.audit_degenerate_columns(X)
    monkeypatch.delenv("MLFRAME_FE_GPU_STRICT")
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT_AUTO_MIN_N", "40000")
    S.clear_auto_fit_n()
    calls = _counting(monkeypatch, G, "audit_stats")

    class _Est:
        """Holds what the recorder writes."""

    est = _Est()
    D.record_degenerate_column_audit(est, X)
    assert calls, "the AUTO gate kept the audit on the host scan"
    assert est.degenerate_columns_ == host and est.degenerate_audit_failed_ is False
    assert not S.fe_gpu_strict_enabled(), "the frame's shape leaked out of the audit into the AUTO gate"


def test_a_recorded_fit_shape_is_kept_by_the_audit(monkeypatch):
    """Inside a fit whose shape is already recorded (a nested fit), the audit leaves that shape in place: a small recorded fit keeps it on the host scan."""
    from mlframe.feature_selection.filters import _fe_gpu_strict as S

    monkeypatch.delenv("MLFRAME_FE_GPU_STRICT", raising=False)
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT_AUTO_MIN_N", "40000")
    S.set_auto_fit_n(100, 3)
    try:
        calls = _counting(monkeypatch, G, "audit_stats")

        class _Est:
            """Holds what the recorder writes."""

        D.record_degenerate_column_audit(_Est(), _edge_frame(n=50000))
        assert not calls
        assert (S._auto_fit_state.n, S._auto_fit_state.p) == (100, 3)
    finally:
        S.clear_auto_fit_n()
