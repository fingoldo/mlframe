"""The interaction credit turns a connected group of accepted pair products into one product of the whole group when that fits held-out data better."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._unary_credit_interaction import merge_product_components
from mlframe.feature_selection.filters.engineered_recipes import apply_recipe, build_unary_credit_multi_product_recipe


def _columns(seed: int, n: int = 4000, k: int = 4) -> np.ndarray:
    """``k`` independent columns away from zero (a product of them is well conditioned)."""
    return np.random.default_rng(seed).uniform(1.0, 3.0, size=(n, k))


def test_a_star_of_pair_products_of_a_four_way_product_becomes_one_product():
    """``y = x0 * x1 * x2 * x3``: the pair search accepts the star ``x3`` times each other column (F5 of the create-keep-drop suite: ``sin(d)`` times ``sq0(a)``, ``recip(b)``, ``log(c)``), which a
    linear head cannot multiply back together; the group becomes the one product of its four columns."""
    X = _columns(0)
    y = np.prod(X, axis=1) + 0.05 * np.random.default_rng(1).standard_normal(X.shape[0])
    assert merge_product_components(X, y, [None] * 4, [(0, 3), (1, 3), (2, 3)], seed=0) == [(0, 1, 2, 3)]


def test_a_sum_of_two_pair_products_keeps_its_pairs():
    """``y = x0 * x1 + x1 * x2`` is connected through ``x1`` but is not one product: the pairs fit the held-out half better and stay."""
    X = _columns(2, k=3)
    y = X[:, 0] * X[:, 1] + X[:, 1] * X[:, 2] + 0.05 * np.random.default_rng(3).standard_normal(X.shape[0])
    assert sorted(merge_product_components(X, y, [None] * 3, [(0, 1), (1, 2)], seed=0)) == [(0, 1), (1, 2)]


def test_separate_pairs_are_returned_unchanged():
    """Two pairs that share no column are not a group of three: nothing is merged."""
    X = _columns(4)
    y = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3]
    assert sorted(merge_product_components(X, y, [None] * 4, [(0, 1), (2, 3)], seed=0)) == [(0, 1), (2, 3)]


def test_a_multi_factor_product_recipe_replays_the_product_of_its_sources():
    """The recipe of a merged group replays ``x0 * x1 * x2 * x3`` from the source columns alone."""
    X = pd.DataFrame(_columns(5), columns=["a", "b", "c", "d"])
    recipe = build_unary_credit_multi_product_recipe(name="mul(a,b,c,d)", sources=["a", "b", "c", "d"], forms=[None] * 4)
    np.testing.assert_allclose(np.asarray(apply_recipe(recipe, X)).ravel(), X.prod(axis=1).to_numpy())
