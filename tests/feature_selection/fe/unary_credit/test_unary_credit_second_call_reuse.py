"""A later unary-credit call of a fit does not re-test a column whose credited form still stands, and the credit's own recipes do not enter the skip fingerprint."""

from types import SimpleNamespace

import numpy as np

from mlframe.feature_selection.filters._fe_unary_credit import credited_forms_in_use
from mlframe.feature_selection.filters._mrmr_fit_impl._fallback_maxt import fallback_maxt_floor
from mlframe.feature_selection.filters._unary_credit_stats import fit_form


def _recipe(name, kind):
    """A stand-in engineered recipe with a name and a kind."""
    return SimpleNamespace(name=name, kind=kind)


def test_credited_form_in_use_alone_or_inside_a_product():
    """A credited form counts as standing only inside the credit's own recipes, alone or in a credited product."""
    x = np.linspace(0.5, 4.0, 200)
    sq0, recip, log, sin = fit_form("sq0", x), fit_form("recip", x), fit_form("log", x), fit_form("sin", x)
    recipes = [_recipe("mul(sq0(a),recip(b))", "unary_credit_product"), _recipe("sin(d)", "unary_credit"), _recipe("add(log(c),sin(x))", "fused")]
    mrmr = SimpleNamespace(_unary_credit_form_objs_={"a": sq0, "b": recip, "c": log, "d": sin}, _engineered_recipes_=recipes)
    kept = credited_forms_in_use(mrmr, {r.name for r in recipes})
    assert set(kept) == {"a", "b", "d"}  # log(c) only occurs inside another family's compound: tested again
    assert kept["a"] is sq0
    assert set(credited_forms_in_use(mrmr, {"mul(sq0(a),recip(b))"})) == {"a", "b"}  # a pruned credit recipe no longer counts
    assert credited_forms_in_use(SimpleNamespace(), {"x"}) == {}


def test_credit_interactions_called_without_the_kept_columns(monkeypatch):
    """A column whose credited form stands is skipped by the interaction test and enters it with that form."""
    import pandas as pd

    import mlframe.feature_selection.filters._fe_unary_credit as credit_mod
    import mlframe.feature_selection.filters._unary_credit_interaction as inter_mod

    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.uniform(0.5, 4.0, 600) for c in "abcd"})
    y = X.a**2 / X.b + np.log(X.c) * np.sin(X.d)
    seen = {}

    def fake_credit(block, y, *, start, skip, seed, passes, ties=True):
        """Records the skip and start lists, credits nothing."""
        seen["skip"], seen["start"] = skip, start
        return [inter_mod.ColumnVerdict(None, 0.0, 1.0, False, 0.0, 0.0, 0.0)] * block.shape[1], [None] * block.shape[1]

    monkeypatch.setattr(inter_mod, "credit_interactions", fake_credit)
    monkeypatch.setattr(inter_mod, "select_products", lambda *a, **k: [])
    monkeypatch.setattr(credit_mod, "pair_operand_names", lambda mrmr, X: ["a", "b", "c", "d"])
    form_a = fit_form("sq0", X.a.to_numpy())
    mrmr = SimpleNamespace(_unary_credit_form_objs_={"a": form_a}, _engineered_recipes_=[_recipe("mul(sq0(a),recip(b))", "unary_credit_product")])
    _verdicts, products = credit_mod._credit_products(mrmr, X, y.to_numpy(), ["a", "b", "c", "d"], {}, {"mul(sq0(a),recip(b))"}, seed=0, verbose=0)
    assert 0 in seen["skip"] and 1 not in seen["skip"]
    assert seen["start"][0] is form_a
    assert products == []


def test_fallback_null_maxima_calibrated_on_noise():
    """The batched null of the fallback floor is reproducible and does not reject pure-noise columns."""
    rng = np.random.default_rng(1)
    n = 4000
    data = np.column_stack([rng.integers(0, 6, n) for _ in range(4)] + [rng.integers(0, 3, n)]).astype(np.int64)
    nbins = np.array([6, 6, 6, 6, 3])
    observed, null_max = fallback_maxt_floor(data, nbins, 4, [0, 1, 2, 3], 0.01, n_perm=499, seed=3)
    assert null_max.shape == (499,) and np.all(null_max > 0)
    again = fallback_maxt_floor(data, nbins, 4, [0, 1, 2, 3], 0.01, n_perm=499, seed=3)[1]
    np.testing.assert_array_equal(null_max, again)
    # noise columns: the observed maximum is an ordinary draw of the null maximum
    p = (1 + np.sum(null_max >= observed.max())) / (1 + null_max.size)
    assert p > 0.01
