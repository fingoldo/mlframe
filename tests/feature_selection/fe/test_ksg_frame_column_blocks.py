"""The KSG scorer's double-precision copy of a wide frame is made in column blocks; a discrete target gives the values of one whole-frame pass."""

import numpy as np
import pandas as pd


def _frame(n=1500, k=9, seed=0):
    """Columns of mixed strength against a binary target; one column holds a NaN."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"c{i}" for i in range(k)])
    X["c0"] += 1.5 * y
    X.loc[3, "c4"] = np.nan
    return X, y


def test_blocked_frame_equals_the_whole_frame(monkeypatch):
    """A 3-column block width over nine columns gives the values of one pass, for a discrete target."""
    import mlframe.feature_selection.filters._orthogonal_ksg_mi_fe as K

    X, y = _frame()
    whole = K._ksg_mi_frame(X, y, n_neighbors=3, random_state=0)
    monkeypatch.setattr(K, "_KSG_FRAME_BLOCK_BYTES", 8 * len(X) * 3)
    blocked = K._ksg_mi_frame(X, y, n_neighbors=3, random_state=0)
    assert whole.shape == (X.shape[1],) and whole[0] > np.median(whole)
    np.testing.assert_array_equal(blocked, whole)


def test_a_continuous_target_takes_the_whole_block(monkeypatch):
    """A continuous target keeps one noise stream across the columns, so the frame is not split."""
    import mlframe.feature_selection.filters._orthogonal_ksg_mi_fe as K

    X, _ = _frame()
    y = np.random.default_rng(1).standard_normal(len(X)) + X["c1"].to_numpy()
    seen = []
    real = K._ksg_mi_batch
    monkeypatch.setattr(K, "_KSG_FRAME_BLOCK_BYTES", 8 * len(X) * 3)
    monkeypatch.setattr(K, "_ksg_mi_batch", lambda M, *a, **kw: (seen.append(M.shape[1]), real(M, *a, **kw))[1])
    K._ksg_mi_frame(X.fillna(0.0), y, n_neighbors=3, random_state=0)
    assert seen == [X.shape[1]]
