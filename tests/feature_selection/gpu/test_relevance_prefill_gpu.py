"""The device prefill of the single-column relevance gains equals what ``evaluate_candidate`` stores from ``mi_direct``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _relevance_prefill_gpu as prefill_mod
from mlframe.feature_selection.filters._analytic_mi_null import analytic_null_min_n
from mlframe.feature_selection.filters.evaluation import mrmr_null_signif_alpha
from mlframe.feature_selection.filters.info_theory import merge_vars
from mlframe.feature_selection.filters.permutation import mi_direct


def test_prefill_equals_mi_direct_rule(monkeypatch):
    """Signal, weak and noise columns of mixed cardinality: the stored gain is the ``mi_direct`` rule (null mean subtracted only when not significant)."""
    pytest.importorskip("cupy")
    monkeypatch.setenv("MLFRAME_RELEVANCE_PREFILL_DEVICE", "1")
    n = max(60_000, analytic_null_min_n() + 1)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, n).astype(np.int8)
    cols = [(y + (rng.random(n) < 0.6)).clip(0, 4), (y * (rng.random(n) < 0.15)), rng.integers(0, 8, n), rng.integers(0, 3, n), rng.integers(0, 16, n)]
    data = np.column_stack([*cols, y]).astype(np.int8)
    nb = np.array([int(data[:, j].max()) + 1 for j in range(data.shape[1])], dtype=np.int64)
    ycol = data.shape[1] - 1
    classes_y, freqs_y, _ = merge_vars(factors_data=data, vars_indices=np.array([ycol]), var_is_nominal=None, factors_nbins=nb, dtype=np.int32)
    cands = [(i, (i,), 0) for i in range(len(cols))]
    stored: dict = {}
    got = prefill_mod.prefill_relevance_mis(cands, data, nb, classes_y, freqs_y, stored, {}, False)
    assert got == len(cols)
    for _i, X, _ne in cands:
        mi, _c, nm, p = mi_direct(data, x=X, y=(ycol,), factors_nbins=nb, classes_y=classes_y, freqs_y=freqs_y, min_nonzero_confidence=0.0, max_failed=2, npermutations=2, dtype=np.int32, return_null_mean=True, base_seed=1)
        want = max(0.0, mi - nm) if p >= mrmr_null_signif_alpha() else mi
        assert stored[X] == pytest.approx(want, rel=1e-6, abs=1e-9)
