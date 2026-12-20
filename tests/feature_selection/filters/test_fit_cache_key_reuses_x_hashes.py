"""The fit's cache key reuses the X content hash and sampled signature ``_fit_signature`` computed, instead of reading the frame twice more; the key is the one computed afresh."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _mrmr_fingerprints as fp
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._fit_cache import _fit_cache_key, _fit_signature


def _stub():
    """Minimal stand-in for the fitted-state-free parts of an MRMR."""
    return SimpleNamespace(get_params=lambda deep=True: {"a": 1}, group_aware_mi=False)


def _data():
    """A mixed frame (a float32 matrix, an int8 and a categorical column) and a named target."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((300, 40)).astype(np.float32), columns=[f"x{j}" for j in range(40)], copy=False)
    X["i"] = rng.integers(0, 5, 300).astype(np.int8)
    X["c"] = pd.Categorical(rng.integers(0, 3, 300).astype(str))
    return X, pd.Series(rng.integers(0, 2, 300), name="y")


def test_the_key_from_the_signature_values_equals_the_fresh_key(monkeypatch):
    """With the values from ``_fit_signature`` the key samples X once and hashes it once in all, and equals the key built without them."""
    X, y = _data()
    calls = {"sig": 0, "hash": 0}
    orig_sig, orig_hash = fp._named_frame_signature, fp._hash_column_views

    def _sig(*a, **k):
        """Count the sampled signatures of a frame."""
        calls["sig"] += 1
        return orig_sig(*a, **k)

    def _hash(*a, **k):
        """Count the full-content passes."""
        calls["hash"] += 1
        return orig_hash(*a, **k)

    monkeypatch.setattr(fp, "_named_frame_signature", _sig)
    monkeypatch.setattr(fp, "_hash_column_views", _hash)
    x_hash, y_hash, _signature, x_sig = _fit_signature(_stub(), y, X)
    key = _fit_cache_key(_stub(), X, y, y_hash, None, x_hash, x_sig)
    assert calls == {"sig": 1, "hash": 1}, calls
    fresh = _fit_cache_key(_stub(), X, y, y_hash, None)
    assert key is not None and key == fresh
