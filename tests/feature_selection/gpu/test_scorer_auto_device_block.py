"""The scorer-ensemble rank table hands the xi, copula MI and tail-dependence scorers one resident block of the columns: their device twins run, and the scores and ranks are the host ones."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_copula_gpu, _orthogonal_xi_gpu, _tail_dependence_gpu
from mlframe.feature_selection.filters import _orthogonal_scorer_auto_fe as S


def _frames(n: int = 20000, k: int = 12):
    """Raw columns, engineered columns that depend on them, and a binary target."""
    rng = np.random.default_rng(5)
    raw = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"x{i}" for i in range(k)])
    eng = pd.DataFrame({f"x{i}__He{d}": (raw[f"x{i}"] ** d).astype(np.float32) for i in range(k) for d in (2, 3)})
    y = ((raw["x0"] ** 2 + raw["x1"] + 0.5 * rng.standard_normal(n)) > 1.0).astype(np.int64).to_numpy()
    return raw, eng, y


def _table(raw, eng, y):
    """The rank table over the three block-reading scorers."""
    return S._compute_per_scorer_rank_table(
        raw, eng, y, scorers=("xi", "copula", "tail_dep"), random_state=0, nbins=10, n_neighbors=3, copula_n_bins=20, dcor_n_sample=500
    )


def test_device_block_scores_equal_the_host_scores(monkeypatch):
    """With the twins routed to the device they read the shared block (each twin runs); scores agree with the host path and the ranks are identical."""
    raw, eng, y = _frames()
    monkeypatch.setattr(S, "_scorer_device_block", lambda *a, **k: None)
    host_table, host_base, host_ranks = _table(raw, eng, y)
    monkeypatch.undo()

    ran = []
    for mod, name in (
        (_orthogonal_xi_gpu, "xi_columns_device"),
        (_orthogonal_copula_gpu, "copula_columns_device"),
        (_tail_dependence_gpu, "tail_dependence_columns_device"),
    ):
        monkeypatch.setattr(mod, "use_device", lambda *a, **k: True)
        real = getattr(mod, name)

        def spy(*a, _real=real, _name=name, **k):
            """Record that the twin ran, then run it."""
            ran.append(_name)
            return _real(*a, **k)

        monkeypatch.setattr(mod, name, spy)
    table, base, ranks = _table(raw, eng, y)
    assert {"xi_columns_device", "copula_columns_device", "tail_dependence_columns_device"} <= set(ran)
    assert base and set(base) == set(host_base)
    for s in ("xi", "copula", "tail_dep"):
        np.testing.assert_allclose(table[f"score_{s}"].to_numpy(), host_table[f"score_{s}"].to_numpy(), rtol=1e-4, atol=1e-6, err_msg=s)
        assert ranks[s] == host_ranks[s], s
        for src in base:
            assert base[src][s] == pytest.approx(host_base[src][s], rel=1e-4, abs=1e-6)


def test_no_block_for_a_column_with_a_missing_value():
    """A non-finite value anywhere keeps the scorers on the host (their device twins need complete columns)."""
    _raw, eng, _y = _frames(n=2000, k=3)
    Xmat = np.ascontiguousarray(eng.to_numpy(dtype=np.float32))
    Xmat[5, 1] = np.nan
    assert S._scorer_device_block(eng, list(eng.columns), Xmat) is None
