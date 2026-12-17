"""Additional coverage for mrmr.py edge cases: validation paths, pickle BC, transform branches, clone-replay."""

from __future__ import annotations

import pickle  # nosec B403 -- test-only local pickle round-trip, never untrusted/network data

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import MRMR


def _make_data(n: int = 200, m: int = 4, seed: int = 0):
    """Make data."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, m))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(np.int32)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(m)])
    return df, y


def _fast_mrmr(**overrides):
    """Fast mrmr."""
    base = dict(full_npermutations=3, baseline_npermutations=2, n_jobs=1, verbose=0, random_seed=42)
    base.update(overrides)
    return MRMR(**base)


# ----------------------------------------------------------------------------
# __init__ kwarg validation
# ----------------------------------------------------------------------------


@pytest.mark.fast
def test_init_quantization_nbins_over_1000_raises():
    """quantization_nbins > 1000 raises ValueError."""
    df, y = _make_data()
    sel = _fast_mrmr(quantization_nbins=2000)
    with pytest.raises(ValueError, match="quantization_nbins"):
        sel.fit(df, y)


def test_init_interactions_max_order_over_5_raises():
    """Init interactions max order over 5 raises."""
    df, y = _make_data()
    sel = _fast_mrmr(interactions_max_order=6)
    with pytest.raises(ValueError, match="interactions_max_order"):
        sel.fit(df, y)


def test_init_fe_max_steps_over_20_raises():
    """Init fe max steps over 20 raises."""
    df, y = _make_data()
    sel = _fast_mrmr(fe_max_steps=25)
    with pytest.raises(ValueError, match="fe_max_steps"):
        sel.fit(df, y)


# ----------------------------------------------------------------------------
# _validate_inputs branches
# ----------------------------------------------------------------------------


def test_validate_inputs_empty_rows_raises():
    """Validate inputs empty rows raises."""
    df = pd.DataFrame(np.empty((0, 3)), columns=list("abc"))
    y = np.array([], dtype=np.int32)
    with pytest.raises(ValueError, match="empty"):
        _fast_mrmr().fit(df, y)


def test_validate_inputs_single_row_raises():
    """Validate inputs single row raises."""
    df = pd.DataFrame(np.array([[1.0, 2.0, 3.0]]), columns=list("abc"))
    y = np.array([1], dtype=np.int32)
    with pytest.raises(ValueError, match="single row"):
        _fast_mrmr().fit(df, y)


def test_validate_inputs_memory_cap_uses_available_ram_not_absolute(monkeypatch):
    """The absolute 1e9-cell cap rejected datasets that comfortably fit on a 128 GB host. The RAM-relative cap accepts a frame whose ~int32 footprint sits well below half of available RAM, even when ``n_rows * n_cols`` exceeds 1e9. Mock ``psutil.virtual_memory`` so the test is deterministic regardless of the actual host."""
    import psutil

    class _FakeVM:
        # 256 GB available -- half is 128 GB, comfortably larger than any realistic test footprint.
        """Groups tests covering FakeVM."""
        available = 256 * 1024**3

    monkeypatch.setattr(psutil, "virtual_memory", lambda: _FakeVM())

    # Build a SHAPE that exceeds the old 1e9 cell ceiling but stays under the new RAM-relative cap. ~5_000_000 rows * 1000 cols = 5e9 cells -> ~5 GB at the
    # int8 codes the guard sizes by since 77dca3c52 (20 GB at int32); under 128 GB half-RAM headroom, above the 4 GB of the tiny host below.
    class _FakeFrame:
        """Groups tests covering FakeFrame."""
        shape = (5_000_000, 1000)

    sel = _fast_mrmr()
    # _validate_inputs is the only thing under test -- y is provided to satisfy the duplicate-column check path. The full fit would OOM the test runner; intercepting after _validate_inputs is sufficient.
    frame = _FakeFrame()
    assert sel._validate_inputs(frame, np.array([0, 1, 0, 1])) is frame

    class _TinyVM:
        """Groups tests covering TinyVM."""

        available = 8 * 1024**3

    monkeypatch.setattr(psutil, "virtual_memory", lambda: _TinyVM())
    with pytest.raises(ValueError, match="half of available"):
        sel._validate_inputs(frame, np.array([0, 1, 0, 1]))


def test_validate_inputs_memory_cap_rejects_when_footprint_exceeds_half_ram(monkeypatch):
    """Under the RAM-relative cap, a frame whose int32 footprint exceeds half of available RAM must still be rejected with a message that mentions both the footprint and the RAM headroom (so the operator knows whether to subsample or free RAM)."""
    import psutil

    class _FakeVM:
        # 2 GB available -> 1 GB headroom; any frame above ~250M cells (1 GB int32) gets rejected.
        """Groups tests covering FakeVM."""
        available = 2 * 1024**3

    monkeypatch.setattr(psutil, "virtual_memory", lambda: _FakeVM())

    class _FakeFrame:
        # 4_000_000 rows * 500 cols = 2e9 cells -> ~2 GB even at the one-byte int8 codes the guard sizes by (77dca3c52), above the 1 GB headroom.
        """Groups tests covering FakeFrame."""
        shape = (4_000_000, 500)

    sel = _fast_mrmr()
    with pytest.raises(ValueError, match=r"available RAM"):
        sel._validate_inputs(_FakeFrame(), np.array([0, 1, 0, 1]))


def test_validate_inputs_duplicate_column_names_raises():
    """Validate inputs duplicate column names raises."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 3)).astype(np.float64), columns=["a", "a", "b"])
    y = (rng.standard_normal(50) > 0).astype(int)
    with pytest.raises(ValueError, match="duplicate column"):
        _fast_mrmr().fit(df, y)


def test_validate_inputs_constant_y_raises():
    """Validate inputs constant y raises."""
    df, _ = _make_data(seed=1)
    y = np.zeros(len(df), dtype=np.int32)
    with pytest.raises(ValueError, match="1 unique value"):
        _fast_mrmr().fit(df, y)


def test_validate_inputs_polars_lazyframe_autocollects():
    """Validate inputs polars lazyframe autocollects."""
    pl = pytest.importorskip("polars")
    df, y = _make_data(seed=2)
    lazy = pl.from_pandas(df).lazy()
    target = pl.Series("y", y)
    with pytest.warns(UserWarning, match="LazyFrame"):
        _fast_mrmr().fit(lazy, target)


def test_validate_inputs_polars_struct_column_raises():
    """Validate inputs polars struct column raises."""
    pl = pytest.importorskip("polars")
    df, y = _make_data(seed=3)
    pldf = pl.from_pandas(df).with_columns(pl.struct(["f0", "f1"]).alias("s"))
    with pytest.raises(ValueError, match="Struct"):
        _fast_mrmr().fit(pldf, pl.Series("y", y))


# ----------------------------------------------------------------------------
# __setstate__ pickle BC
# ----------------------------------------------------------------------------


def test_setstate_injects_legacy_defaults():
    """Old pickle without newer attrs gets defaults injected by __setstate__."""
    sel = _fast_mrmr()
    # Build a minimal legacy state lacking newer attrs
    state = sel.__dict__.copy()
    # Pretend old pickle: strip every newer attribute
    for k in ("max_confirmation_cand_nbins", "fe_fallback_to_all", "_engineered_features_", "_engineered_recipes_", "ran_out_of_time_"):
        state.pop(k, None)
    fresh = _fast_mrmr.__wrapped__() if hasattr(_fast_mrmr, "__wrapped__") else MRMR(random_state=42, verbose=0)
    fresh.__setstate__(state)
    # All legacy-default attrs are now present:
    assert hasattr(fresh, "_engineered_features_")
    assert hasattr(fresh, "_engineered_recipes_")
    assert getattr(fresh, "fe_fallback_to_all", None) in (True, False)


def test_pickle_round_trip_smoke():
    """Fit -> pickle -> unpickle -> transform produces same output."""
    df, y = _make_data(seed=10)
    sel = _fast_mrmr().fit(df, y)
    blob = pickle.dumps(sel)
    other = pickle.loads(blob)  # nosec B301 -- round-trip of a locally-created, trusted object
    a = sel.transform(df)
    b = other.transform(df)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ----------------------------------------------------------------------------
# transform / get_feature_names_out edges
# ----------------------------------------------------------------------------


def test_transform_unfitted_raises_not_fitted_error():
    """Transform unfitted raises not fitted error."""
    from sklearn.exceptions import NotFittedError

    df, _ = _make_data()
    with pytest.raises(NotFittedError):
        _fast_mrmr().transform(df)


def test_get_feature_names_out_unfitted_raises():
    """Get feature names out unfitted raises."""
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        _fast_mrmr().get_feature_names_out()


def test_get_feature_names_out_includes_engineered():
    """After fit, get_feature_names_out concatenates raw + engineered names."""
    df, y = _make_data(seed=20)
    sel = _fast_mrmr().fit(df, y)
    names = sel.get_feature_names_out()
    assert isinstance(names, np.ndarray)
    # Length matches transform output column count
    out = sel.transform(df)
    n_cols = out.shape[1] if hasattr(out, "shape") else len(out.columns)
    assert len(names) == n_cols


def test_transform_numpy_input():
    """Numpy 2D X path is distinct from the pandas path."""
    df, y = _make_data(seed=21)
    sel = _fast_mrmr().fit(df, y)
    arr = df.to_numpy()
    out = sel.transform(arr)
    assert out.shape[0] == arr.shape[0]


def test_transform_polars_input():
    """Polars DataFrame transform path returns a polars frame whose columns match get_feature_names_out."""
    pl = pytest.importorskip("polars")
    df, y = _make_data(seed=22)
    sel = _fast_mrmr().fit(df, y)
    names = list(sel.get_feature_names_out())
    pldf = pl.from_pandas(df)
    out = sel.transform(pldf)
    # Polars in -> polars out; never silently coerced to pandas/ndarray.
    assert isinstance(out, pl.DataFrame)
    assert out.shape == (df.shape[0], len(names))
    assert list(out.columns) == names


def test_transform_column_drift_raises():
    """Drop a selected column post-fit; transform must raise RuntimeError, not KeyError."""
    df, y = _make_data(seed=23)
    sel = _fast_mrmr().fit(df, y)
    # A fit on informative data must select at least one feature; the first selected name on this seed is a raw column, so dropping it makes transform's support_
    # check fail. Asserting non-emptiness first keeps the raises unconditional: an empty get_feature_names_out regression now fails here instead of silently skipping
    # the drift guard.
    names = sel.get_feature_names_out()
    assert len(names) >= 1
    drop_col = str(names[0])
    assert drop_col in df.columns
    df2 = df.drop(columns=[drop_col])
    with pytest.raises(RuntimeError, match=r"column"):
        sel.transform(df2)


def test_transform_all_cols_selected_identity_fast_path():
    """transform output columns equal get_feature_names_out; when every raw col is selected with no engineered recipes the identity fast path returns X frame-equal."""
    df = pd.DataFrame(
        {"a": np.linspace(-3, 3, 50), "b": np.linspace(0, 1, 50)},
    )
    y = (df["a"] > 0).astype(np.int32).to_numpy()
    sel = _fast_mrmr(min_relevance_gain=1e-12).fit(df, y)
    names = list(sel.get_feature_names_out())
    out = sel.transform(df)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (df.shape[0], len(names))
    assert list(out.columns) == names
    # Identity fast path only when the selection is exactly the raw input columns (no engineered features). On this fixture MRMR may pick a subset, so the identity
    # equality is asserted only when that precondition actually holds.
    if names == list(df.columns):
        assert out.equals(df)


# ----------------------------------------------------------------------------
# _FIT_CACHE behaviour
# ----------------------------------------------------------------------------


def test_fit_cache_clear_resets_state():
    """Clearing _FIT_CACHE forces a fresh fit on the same arrays."""
    df, y = _make_data(seed=30)
    MRMR._FIT_CACHE.clear()
    _fast_mrmr().fit(df, y)
    # Cache should have at least one entry after fit
    assert len(MRMR._FIT_CACHE) >= 1
    MRMR._FIT_CACHE.clear()
    assert len(MRMR._FIT_CACHE) == 0


# ----------------------------------------------------------------------------
# Clone-replay helper
# ----------------------------------------------------------------------------


def test_replay_fitted_state_preserves_constructor_params():
    """_replay_fitted_state copies fitted attrs from source onto target without touching constructor params."""
    from mlframe.feature_selection.filters.mrmr import _replay_fitted_state

    df, y = _make_data(seed=40)
    src = _fast_mrmr(random_seed=42).fit(df, y)
    tgt = _fast_mrmr(random_seed=99)  # different seed
    n_replayed = _replay_fitted_state(target=tgt, source=src)
    assert n_replayed > 0
    assert tgt.random_seed == 99  # constructor param preserved
    assert hasattr(tgt, "support_")  # fitted attr replayed


# ----------------------------------------------------------------------------
# Module-level helpers
# ----------------------------------------------------------------------------


def test_target_to_numpy_values_various_inputs():
    """Target to numpy values various inputs."""
    from mlframe.feature_selection.filters.mrmr import _target_to_numpy_values

    arr = np.array([1, 2, 3])
    np.testing.assert_array_equal(_target_to_numpy_values(arr), arr)
    series = pd.Series([1, 2, 3])
    np.testing.assert_array_equal(_target_to_numpy_values(series), np.array([1, 2, 3]))
    df = pd.DataFrame({"y": [1, 2, 3]})
    # A single-column DataFrame keeps its 2-D shape (n, 1) and carries the same values.
    out = _target_to_numpy_values(df)
    assert out.shape == (3, 1)
    np.testing.assert_array_equal(out.ravel(), np.array([1, 2, 3]))


def test_content_array_signature_deterministic():
    """Content array signature deterministic."""
    from mlframe.feature_selection.filters.mrmr import _content_array_signature

    arr1 = np.arange(100, dtype=np.float64).reshape(20, 5)
    arr2 = np.arange(100, dtype=np.float64).reshape(20, 5)
    assert _content_array_signature(arr1) == _content_array_signature(arr2)


def test_hashable_params_signature_invariant_to_dict_order():
    """Hashable params signature invariant to dict order."""
    from mlframe.feature_selection.filters.mrmr import _hashable_params_signature

    a = _hashable_params_signature({"x": 1, "y": 2})
    b = _hashable_params_signature({"y": 2, "x": 1})
    assert a == b
