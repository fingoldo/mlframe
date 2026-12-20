"""The held-out probe of the protection passes reads the selected design columns on its first call, never when no candidate is tested, and scores like the eager probe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy import _heldout_gate as G


def _frame(seed: int = 0, n: int = 600):
    """Two raw columns, one engineered column held in the snapshot, and a target driven by all three plus a fourth signal."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    eng = rng.normal(size=n)
    extra = rng.normal(size=n)
    y = X["a"].to_numpy() + 0.5 * X["b"].to_numpy() + eng + 2.0 * extra + 0.1 * rng.normal(size=n)
    return X, {"e": eng}, y, extra


def test_no_column_is_read_until_a_candidate_is_tested(monkeypatch):
    """Making the probe reads nothing; the first call reads each selected column once, later calls read nothing more."""
    X, snap, y, extra = _frame()
    reads = []
    real = G.host_as
    monkeypatch.setattr(G, "host_as", lambda v, dt: (reads.append(1), real(v, dt))[1])
    probe = G.LazyHeldoutProbe(X=X, cols=["a", "b", "e"], selected_vars=[0, 1, 2], eng_continuous_snapshot=snap, y_gate=y, random_seed=0)
    assert reads == []
    probe(extra)
    assert len(reads) == 3
    probe(extra * 2.0)
    assert len(reads) == 3


def test_it_scores_like_the_eager_probe_on_the_set_selected_when_made():
    """Equal gains to ``build_heldout_incr_probe`` over the same design; a later change to the caller's selected list does not move the baseline."""
    X, snap, y, extra = _frame(1)
    selected = [0, 2]
    probe = G.LazyHeldoutProbe(X=X, cols=["a", "b", "e"], selected_vars=selected, eng_continuous_snapshot=snap, y_gate=y, random_seed=0)
    selected.append(1)  # a re-add after the probe was made
    cols = G.selected_design_columns(X=X, cols=["a", "b", "e"], selected_vars=[0, 2], eng_continuous_snapshot=snap, y_ref=y)
    eager = G.build_heldout_incr_probe(y_gate=y, sel_value_cols=cols, random_seed=0)
    for cand, src in ((extra, None), (X["b"].to_numpy(), X["a"].to_numpy())):
        assert probe(cand, src) == eager(cand, src)
    assert len(probe.sel_value_cols) == 2
