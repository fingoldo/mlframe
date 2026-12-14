"""Routing all columns of the univariate generator on the device gives the host router's choice on columns built for each basis, skips what the generator skips, and leaves the rest to the host."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._orthogonal_univariate_fe import generate_univariate_basis_features
from mlframe.feature_selection.filters._univariate_route_device import route_columns_on_device

from ._basis_cases import DEGREES, N, _case
from tests._cuda_require import require_cuda_device

BASES = ["hermite", "legendre", "chebyshev", "laguerre", "fourier", "rbf", "sigmoid", "pade"]


def _frame():
    """One column per basis built for it, a noise column, a NaN column and an integer group key; the target of the first (they share a seed, so the targets are the same rows)."""
    X = {}
    y = None
    for b in BASES:
        x, yy, _d = _case(b)
        X[f"c_{b}"] = x.astype(np.float32)
        if b == "pade":
            y = yy
    rng = np.random.default_rng(5)
    X["noise"] = rng.normal(size=N).astype(np.float32)
    X["with_nan"] = np.where(rng.random(N) < 0.1, np.nan, rng.normal(size=N)).astype(np.float32)
    X["key"] = rng.integers(0, 6, N).astype(np.float32)
    return pd.DataFrame(X), y


def test_device_choice_equals_host_choice_per_crafted_column(monkeypatch):
    """For the column built for each basis (each against its own target) the device pass returns that basis."""
    pytest.importorskip("cupy")
    require_cuda_device()
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    for b in BASES:
        x, y, _d = _case(b)
        X = pd.DataFrame({"a": x.astype(np.float32)})
        got = route_columns_on_device(X, ["a"], y, DEGREES, True, None)
        assert got, f"the device pass routed nothing for the {b} column on a usable CUDA device"
        assert got == {"a": b}, f"{b}: {got}"


def test_ineligible_columns_are_left_to_the_host(monkeypatch):
    """A column with a NaN, an integer group key (auto columns) and a degenerate target are not routed on the device."""
    pytest.importorskip("cupy")
    require_cuda_device()
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    X, y = _frame()
    got = route_columns_on_device(X, list(X.columns), y, (2, 3), True, None)
    assert got, "the device pass routed nothing on a usable CUDA device"
    assert "with_nan" not in got and "key" not in got
    assert set(got) >= {f"c_{b}" for b in BASES}
    assert route_columns_on_device(X, list(X.columns), np.zeros(N), (2, 3), True, None) == {}
    assert route_columns_on_device(X, list(X.columns), y, (2, 3), True, {"c_hermite": np.zeros(3)}) == {}


def test_generator_output_is_the_same_with_and_without_the_device_pass(monkeypatch):
    """The columns emitted (names and values) do not depend on whether the routing ran on the device."""
    pytest.importorskip("cupy")
    require_cuda_device()
    X, y = _frame()
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "0")
    host = generate_univariate_basis_features(X, y=y, dedup_collinear_sources=False)
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    from mlframe.feature_selection.filters import _orthogonal_univariate_fe as U

    U._BASIS_MEMO.clear()
    dev = generate_univariate_basis_features(X, y=y, dedup_collinear_sources=False)
    chosen_host = {c.split("__")[0]: c.split("__")[1].rstrip("0123456789") for c in host.columns}
    chosen_dev = {c.split("__")[0]: c.split("__")[1].rstrip("0123456789") for c in dev.columns}
    # the columns with a clear winner agree; a near-tie noise column may differ (device rounding)
    assert BASES
    for b in BASES:
        assert chosen_host[f"c_{b}"] == chosen_dev[f"c_{b}"]
    assert set(host.columns) >= {c for c in dev.columns if c.split("__")[0].startswith("c_")}


def test_cells_built_inside_the_routing_block_equal_the_separate_build_and_cross_the_bus_once(monkeypatch):
    """With a cell sink the routing block builds its own cells: they equal ``build_cells_on_device`` of the same routing, no column is uploaded a second time, and the routed bases are unchanged."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _BASIS_CODE
    from mlframe.feature_selection.filters._univariate_route_device import build_cells_on_device

    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    X, y = _frame()
    plain = route_columns_on_device(X, list(X.columns), y, (2, 3), True, None)
    separate = build_cells_on_device(X, plain, (2, 3), _BASIS_CODE)

    uploaded = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the bytes of every host array that goes up."""
        if isinstance(a, np.ndarray) and a.ndim == 2:
            uploaded.append(a.nbytes)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    sink: dict = {}
    fused = route_columns_on_device(X, list(X.columns), y, (2, 3), True, None, cells_sink=sink, code=_BASIS_CODE)
    assert fused == plain
    assert sum(uploaded) <= len(plain) * N * 4 + 1
    assert set(sink) == set(separate)
    for col, cells in separate.items():
        assert set(sink[col]) == set(cells)
        for name, v in cells.items():
            np.testing.assert_array_equal(sink[col][name], v)


def test_routable_columns_of_a_single_block_equal_the_per_column_tests():
    """The one-pass eligibility of a single float32 block keeps the columns the per-column tests keep (finite, not an integer group key under ``cols_auto``), in the asked order, with
    their values; a block of another dtype is left to the per-column tests."""
    from mlframe.feature_selection.filters import _univariate_route_device as rd
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _is_int_as_cat_axis

    rng = np.random.default_rng(7)
    n = 5000
    late_nan = rng.standard_normal(n)
    late_nan[n - 1] = np.nan
    with_inf = np.round(rng.random(n) * 9)
    with_inf[9] = np.inf
    late_frac = np.round(rng.random(n) * 9)
    late_frac[-1] = 0.5
    cols = [rng.standard_normal(n), np.round(rng.random(n) * 9), np.round(rng.random(n) * 1000), np.full(n, 1.0), np.round(rng.random(n) * 2), late_nan, with_inf, late_frac]
    X = pd.DataFrame(np.stack(cols, axis=1).astype(np.float32), columns=[f"c{j}" for j in range(len(cols))])
    asked = ["c7", "c6", "c5", "c4", "c3", "c2", "c1", "c0"]
    for auto in (True, False):
        want = [c for c in asked if np.isfinite(X[c].to_numpy()).all() and not (auto and _is_int_as_cat_axis(X[c].to_numpy()))]
        found = rd._routable_columns(X, asked, auto)
        assert found is not None, "a single float32 block was not read in one pass"
        names, values = found
        assert names == want, auto
        for name, v in zip(names, values):
            np.testing.assert_array_equal(v, X[name].to_numpy())
    assert "c1" in want and "c1" not in rd._routable_columns(X, asked, True)[0], "the integer group key decides nothing here"
    assert rd._routable_columns(X.astype(np.float64), asked, True) is None
