"""Audit 36-F1: ``analyse_and_clean_features(update_data=False)`` must not change the caller's frame dtypes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.preprocessing.cleaning import analyse_and_clean_features


def test_default_call_does_not_mutate_caller_frame() -> None:
    """A fewly-valued object column stays object in the caller's frame."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"c": rng.choice(list("abc"), 2000).astype(object), "x": rng.standard_normal(2000)})
    analyse_and_clean_features(df, verbose=False)
    assert df["c"].dtype == object
