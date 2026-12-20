"""The honest-OOF prediction key is a collision-safe digest of the fit mask."""

from __future__ import annotations

import numpy as np

from mlframe.training.composite.discovery._honest_oof_select import prediction_key


def test_key_is_bytes_digest_and_mask_sensitive():
    """Equal masks give equal keys, a one-row flip gives a different key."""
    a = np.ones(100, dtype=bool)
    b = a.copy()
    b[7] = False
    assert isinstance(prediction_key(a), bytes)
    assert prediction_key(a) == prediction_key(a.copy())
    assert prediction_key(a) != prediction_key(b)
