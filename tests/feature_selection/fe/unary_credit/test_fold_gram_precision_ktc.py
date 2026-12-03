"""The Gram precision of the device fold fits: the untuned rule is float32, the forced side wins over the KTC choice, the choice is one
of the two precisions, and the two precisions agree on the fold errors within the sweep tolerance."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fold_gram_precision_ktc as K
from mlframe.feature_selection.filters import _unary_credit_folds_gpu as folds_gpu


def test_untuned_rule_is_float32():
    """Without a tuning the partials run in float32."""
    assert K._gram_fallback_choice(10000, 20) == "float"


def test_gram_variant_is_one_of_the_two_precisions():
    """The lookup, whether it reads a measured region or falls back, answers float or double."""
    assert K.gram_variant(10000, 20) in ("float", "double")


def test_forced_side_wins_over_the_choice(monkeypatch):
    """``GRAM_FLOAT32`` set to a side decides the precision; the KTC lookup is not consulted."""
    monkeypatch.setattr(K, "_GRAM_SPEC", None)
    monkeypatch.setattr(folds_gpu, "GRAM_FLOAT32", False)
    assert folds_gpu.gram_is_float32(10000, 20) is False
    monkeypatch.setattr(folds_gpu, "GRAM_FLOAT32", True)
    assert folds_gpu.gram_is_float32(10000, 20) is True


def test_unforced_precision_follows_the_choice(monkeypatch):
    """With no forced side the precision is the KTC answer."""
    monkeypatch.setattr(folds_gpu, "GRAM_FLOAT32", None)
    monkeypatch.setattr(K, "gram_variant", lambda n, F: "double")
    assert folds_gpu.gram_is_float32(10000, 20) is False
    monkeypatch.setattr(K, "gram_variant", lambda n, F: "float")
    assert folds_gpu.gram_is_float32(10000, 20) is True


def test_lookup_failure_falls_back_to_the_untuned_rule(monkeypatch):
    """A failing lookup answers the untuned rule instead of raising."""

    class _Broken:
        """A lookup object whose choose always fails."""

        def choose(self, **dims):
            """Raise, as a lookup with no cache does."""
            raise RuntimeError("no cache")

    monkeypatch.setattr(K, "_GRAM_SPEC", _Broken())
    assert K.gram_variant(10000, 20) == "float"


def test_sweep_inputs_have_the_credit_shape():
    """The sweep inputs are a target of ``n`` rows, a base of 4 columns and ``F`` blocks of 6 columns."""
    y, base, blocks = K._make_gram_inputs({"n": 300, "F": 3})
    assert y.shape == (300,) and base.shape == (300, 4) and blocks.shape == (3, 300, 6)


def test_float_and_double_partials_agree_on_the_fold_errors():
    """The two precisions give the same fold MAE to the sweep tolerance on a sweep-shaped input."""
    pytest.importorskip("cupy")
    y, base, blocks = K._make_gram_inputs({"n": 2000, "F": 4})
    d = K._run_variant("double")(y, base, blocks)
    f = K._run_variant("float")(y, base, blocks)
    rel = np.abs(f - d) / np.maximum(np.abs(d), 1e-300)
    assert float(rel.max()) <= K._EQUIV_RTOL
