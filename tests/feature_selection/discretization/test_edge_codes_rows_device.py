"""The row-major float32 edge-codes kernel gives the double comparison's codes, transposed, for every edge placement a float32 value can meet."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters.discretization import _partition_codes_gpu as PC


def _edges(x: np.ndarray, n_edges: int, rng) -> np.ndarray:
    """Ascending double edges per column: quantiles, one exactly at a float32 value, one between two adjacent float32 values, one beyond the float32 range."""
    q = np.quantile(x.astype(np.float64), np.linspace(0, 1, n_edges + 2)[1:-1], axis=1).T
    v = np.float32(x[0, min(7, x.shape[1] - 1)])
    q[:, 0] = float(v)  # exactly at a value
    if n_edges > 1:
        q[:, 1] = float(v) + 0.5 * (float(np.nextafter(v, np.float32(np.inf))) - float(v))  # between two adjacent floats
    if n_edges > 2:
        q[:, -1] = 1e300  # above every float32
    return np.sort(q, axis=1)


@pytest.mark.parametrize("b,n,n_edges", [(1, 1, 1), (3, 31, 2), (64, 33, 5), (65, 1000, 17), (167, 4099, 17), (200, 2000, 40)])
def test_rows_kernel_equals_the_double_kernel_transposed(b, n, n_edges):
    """Same codes as ``edge_codes_block_device`` (double comparison) laid out ``(n, b)``, for ragged tiles, ties at an edge and edges off the float32 grid."""
    rng = np.random.default_rng(b * 1000 + n)
    x = rng.standard_normal((b, n)).astype(np.float32)
    if n > 40:
        x[:, 20:40] = x[0, 7]  # a run of ties at the edge placed exactly on a value (``_edges`` reads the same value)
    xd = cp.asarray(x)
    edges = _edges(x, n_edges, rng)
    ref = cp.ascontiguousarray(PC.edge_codes_block_device(cp, xd, edges, np.int8).T)
    got = PC.edge_codes_rows_device(cp, xd, edges, np.int8)
    assert got.shape == (n, b) and got.flags.c_contiguous
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(ref))


def test_ceil_float32_bounds_every_double_from_above():
    """The rounded edge is the least float32 not below the double: ``e <= v`` and ``ceil32(e) <= v`` agree for float32 neighbours of every edge."""
    rng = np.random.default_rng(5)
    e = np.concatenate([rng.standard_normal(200), [0.0, -0.0, 1e-45, -1e-45, 3.4e38, 3.5e38, -3.5e38, np.inf, -np.inf]])
    f = PC._ceil_float32(e)
    assert f.dtype == np.float32
    for ei, fi in zip(e, f):
        with np.errstate(over="ignore"):
            near = (fi, np.nextafter(fi, np.float32(-np.inf)), np.nextafter(fi, np.float32(np.inf)))
        for v in near:
            if np.isfinite(v):
                assert (ei <= float(v)) == (fi <= v)


def test_the_fused_quantile_path_takes_the_rows_kernel(monkeypatch):
    """The device quantile edges with fused codes write through the row-major kernel, and the codes match the host coding of the same edges."""
    from mlframe.feature_selection.filters.discretization import _partition_edges_gpu as PE

    calls = []
    real = PE.edge_codes_rows_device

    def _spy(*a):
        """Count the row-major launches."""
        calls.append(1)
        return real(*a)

    monkeypatch.setattr(PE, "edge_codes_rows_device", _spy)
    rng = np.random.default_rng(9)
    x = rng.standard_normal((5000, 40)).astype(np.float32)
    codes = np.full((5000, 40), -1, dtype=np.int8)
    fused = {"codes": codes, "done": np.zeros(40, dtype=bool)}
    got = PE.quantile_order_stats_device(np.asfortranarray(x), 10, fused=fused)
    assert got is not None and calls and fused["done"].all()
    edges = got[0]
    for j in range(40):
        ref = np.searchsorted(edges[j, 1:-1], x[:, j].astype(np.float64), side="right")
        np.testing.assert_array_equal(codes[:, j], ref)
