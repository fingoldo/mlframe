"""``_prefer_engineered_order`` finds the leading band as an array: the order it returns equals the per-candidate walk's on random gains with ties, NaNs and engineered
names inside and outside the band."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from mlframe.feature_selection.filters._confirm_predictor_engineered import _candidate_is_engineered, _prefer_engineered_order


def _walk(order, expected_gains, ctx):
    """The per-candidate walk the array form replaced."""
    rel_eps = float(getattr(ctx, "prefer_engineered_rel_eps", 0.0) or 0.0)
    if rel_eps <= 0.0 or len(order) < 2:
        return np.asarray(order)
    gains = np.asarray(expected_gains, dtype=np.float32)
    top_gain = gains[order[0]]
    if not (top_gain > 0.0):
        return np.asarray(order)
    tol = rel_eps * abs(top_gain)
    leading, engineered, rest = [], [], []
    seen_band = True
    for cand_idx in order:
        if seen_band and (top_gain - gains[cand_idx]) <= tol:
            (engineered if _candidate_is_engineered(ctx.candidates[cand_idx], ctx.factors_names, ctx.raw_feature_names) else leading).append(cand_idx)
        else:
            seen_band = False
            rest.append(cand_idx)
    if not engineered:
        return np.asarray(order)
    return np.asarray(engineered + leading + rest, dtype=order.dtype)


def test_band_matches_the_walk(monkeypatch):
    """Same order as the walk over many random cases."""
    monkeypatch.setattr("mlframe.feature_selection.filters._confirm_predictor_engineered._crit_np_dtype", lambda: np.float32)
    rng = np.random.default_rng(0)
    for case in range(300):
        m = int(rng.integers(2, 60))
        names = [f"x{i}" if rng.random() < 0.6 else f"sqr(x{i})" for i in range(m)]
        gains = rng.choice([0.5, 0.49, 0.45, 0.3, -0.1, np.nan], size=m).astype(np.float64)
        order = np.argsort(-np.nan_to_num(gains, nan=-9.0), kind="stable").astype(np.int64)
        if case % 7 == 0:
            order = rng.permutation(order)
        ctx = SimpleNamespace(
            prefer_engineered_rel_eps=float(rng.choice([0.0, 0.02, 0.2])), factors_names=names, raw_feature_names={n for n in names if "(" not in n},
            candidates=[(i,) for i in range(m)],
        )
        got = _prefer_engineered_order(order, gains, ctx)
        np.testing.assert_array_equal(got, _walk(order, gains, ctx), err_msg=f"case {case}")
        assert got.dtype == order.dtype
