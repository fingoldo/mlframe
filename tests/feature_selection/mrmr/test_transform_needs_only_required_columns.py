"""``MRMR.transform`` of a named frame needs only the columns ``_get_required_original_feature_names`` lists, in any order, not every fit-time column.

The use: a fitted selector that uses a handful of a wide store's columns reads only those at predict time
(``pl.read_parquet(path, columns=fs._get_required_original_feature_names())``) instead of loading tens of thousands it ignores. The output must equal the transform of
the full frame, under ``redundancy_policy='drop'`` too, where a raw operand of a selected engineered column is absent from the output but still read by its replay.

sklearn's own estimators reject a frame whose names or order differ from fit (``check_dataframe_column_names_consistency``) because they read columns by position;
MRMR reads every column of a named frame by name, so a subset or a reordering cannot shift a column. A plain ndarray is still read by position and needs the full width.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

_N_NOISE = 30


def _frame(n: int = 3000, seed: int = 3) -> "tuple[pd.DataFrame, pd.Series]":
    """Six informative-or-operand columns plus ``_N_NOISE`` noise columns; the target needs a product and a square, so the FE steps engineer columns."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.standard_normal(n) for c in "abcdef"})
    for j in range(_N_NOISE):
        X[f"noise_{j}"] = rng.standard_normal(n)
    y = pd.Series(((X.a * X.b + 0.5 * X.c**2 + 0.2 * rng.standard_normal(n)) > 0.3).astype(int))
    return X, y


@pytest.fixture(scope="module", params=["drop", "emit_both"])
def fitted(request):
    """One fitted MRMR per redundancy policy, with its training frame."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _frame()
    m = MRMR(
        verbose=0, random_seed=0, fe_max_steps=2, dcd_enable=False, build_friend_graph=False, stability_selection_method="classic", retain_artifacts=False,
        fe_hybrid_orth_enable=True, redundancy_policy=request.param,
    )
    m.fit(X, y)
    return m, X


def test_required_names_cover_support_and_recipe_operands(fitted):
    """The list is in fit order, holds every selected raw column and every raw source of an engineered recipe, and leaves the noise out."""
    m, X = fitted
    req = m._get_required_original_feature_names()
    names = [str(c) for c in m.feature_names_in_]
    assert req == [n for n in names if n in set(req)]
    selected = {names[int(i)] for i in np.asarray(m.support_)}
    assert selected <= set(req)
    recipes = list(m._engineered_recipes_)
    assert recipes, "the fixture must engineer columns, else the recipe operands are not exercised"
    from mlframe.feature_selection.filters._mrmr_validate_transform import recipe_source_names

    assert recipe_source_names(recipes, set(names)) & set(names) <= set(req)
    assert len(req) < X.shape[1] // 2, f"the required set should be far narrower than the {X.shape[1]} fit columns, got {req}"


def test_pandas_subset_in_any_order_transforms_like_the_full_frame(fitted):
    """A pandas frame of only the required columns, shuffled, gives the full frame's transform exactly; dropping a required column raises."""
    m, X = fitted
    full = m.transform(X)
    req = m._get_required_original_feature_names()
    order = list(np.random.default_rng(1).permutation(req))
    sub = X[order]
    out = m.transform(sub)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), full.reset_index(drop=True))
    for name in req:
        with pytest.raises((RuntimeError, KeyError)):
            m.transform(sub.drop(columns=[name]))


def test_polars_subset_in_any_order_transforms_like_the_full_frame(fitted):
    """The polars path selects and replays by name too: a shuffled required-only frame gives the full frame's transform."""
    pl = pytest.importorskip("polars")
    m, X = fitted
    full = m.transform(pl.from_pandas(X))
    req = m._get_required_original_feature_names()
    order = list(np.random.default_rng(2).permutation(req))
    out = m.transform(pl.from_pandas(X[order]))
    assert out.columns == full.columns
    np.testing.assert_array_equal(out.to_numpy(), full.to_numpy())


def test_ndarray_input_still_needs_every_fit_column(fitted):
    """An ndarray has no names: the full fit-time width transforms, a narrower array is rejected rather than read by shifted positions."""
    m, X = fitted
    np.testing.assert_array_equal(np.asarray(m.transform(X.to_numpy())), np.asarray(m.transform(X)))
    with pytest.raises(ValueError):
        m.transform(X[m._get_required_original_feature_names()].to_numpy())


def test_unfitted_estimator_raises():
    """Asking an unfitted MRMR raises ``NotFittedError``."""
    from sklearn.exceptions import NotFittedError

    from mlframe.feature_selection.filters.mrmr import MRMR

    with pytest.raises(NotFittedError):
        MRMR()._get_required_original_feature_names()
