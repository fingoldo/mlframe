"""A pickle from before ``MRMR.signature`` existed unpickles with ``signature = None`` and the next ``fit`` runs (tracker AUD23-03)."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters.mrmr import MRMR


def test_a_pickle_without_the_signature_attribute_refits():
    """Drop ``signature`` from the pickled state (as an old pickle lacks it): ``__setstate__`` restores ``None`` and ``fit`` works."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.standard_normal(300), "b": rng.standard_normal(300)})
    y = (X["a"] > 0).astype(int)
    sel = MRMR(verbose=0, random_seed=0, fe_max_steps=0)
    state = sel.__getstate__() if hasattr(sel, "__getstate__") else dict(sel.__dict__)
    state = dict(state)
    state.pop("signature", None)
    legacy = MRMR.__new__(MRMR)
    legacy.__setstate__(state)
    assert legacy.signature is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        legacy.fit(X, y)
    assert "a" in list(legacy.get_feature_names_out())
    clone = pickle.loads(pickle.dumps(legacy))  # nosec B301 - a round trip of the object this test just built
    assert list(clone.get_feature_names_out()) == list(legacy.get_feature_names_out())
