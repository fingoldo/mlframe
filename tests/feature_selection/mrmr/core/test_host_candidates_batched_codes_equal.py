"""The batched host binning of the binagg candidates gives the codes of the per-column binner, NaN and low-cardinality columns included."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._binned_numeric_agg_cands import HostCandidates
from mlframe.feature_selection.filters._binned_numeric_agg_redundancy import _candidate_codes
from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin


def test_batched_codes_equal_the_per_column_codes(monkeypatch):
    """Heavy-tailed, few-valued and NaN-holding columns: every candidate's codes equal ``_quantile_bin`` of its column."""
    monkeypatch.setattr("mlframe.feature_selection.filters._gpu_strict_fe.fe_gpu_strict_resident_enabled", lambda: False)
    rng = np.random.default_rng(0)
    n = 5000
    df = pd.DataFrame({f"c{i}": (rng.standard_normal(n) ** 3 if i % 3 else rng.integers(0, 5, n).astype(float)) for i in range(40)})
    df.loc[::7, "c5"] = np.nan
    cands = HostCandidates(df, _quantile_bin, _candidate_codes)
    for name in df.columns:
        want = np.asarray(_quantile_bin(df[name].to_numpy(dtype=np.float32), nbins=10))
        assert np.array_equal(np.asarray(cands.codes(name, 10)), want), name
