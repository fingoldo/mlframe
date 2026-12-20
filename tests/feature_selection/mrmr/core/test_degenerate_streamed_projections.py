"""The streamed collinearity pass: the compiled candidate search returns the pairs the Python window loop returned, and the extra projections leave only the real pairs as candidates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _mrmr_degenerate_collinear as dg


def _loop_candidates(order: np.ndarray, proj: np.ndarray, window: float) -> list:
    """The Python window loop the compiled search replaced."""
    mag = np.abs(proj[order, 0])
    out = []
    for pos, a in enumerate(order):
        hi = int(np.searchsorted(mag, mag[pos] + window, side="right"))
        near = order[pos + 1 : hi]
        if near.size == 0:
            continue
        ambiguous = np.minimum(abs(proj[a, 0]), np.abs(proj[near, 0])) <= window
        product = proj[a, 0] * proj[near, 0]
        same = (np.max(np.abs(proj[a] - proj[near]), axis=1) <= window) & (ambiguous | (product >= 0))
        flip = (np.max(np.abs(proj[a] + proj[near]), axis=1) <= window) & (ambiguous | (product <= 0))
        out.extend((min(int(a), int(b)), max(int(a), int(b))) for b in near[same | flip])
    return out


@pytest.mark.parametrize("q", [3, 5, 8])
@pytest.mark.parametrize("window", [0.05, 0.14, 0.4])
def test_compiled_search_returns_the_loop_pairs(q, window):
    """Same pairs in the same order, sign flips and first projections near zero included."""
    rng = np.random.default_rng(3)
    proj = rng.standard_normal((2000, q))
    proj[10] = proj[3]
    proj[20] = -proj[7]
    proj[50, 0] = 0.01
    proj[51] = proj[50]
    proj[51, 0] = -0.01
    order = np.ascontiguousarray(np.argsort(np.abs(proj[:, 0]), kind="stable"), dtype=np.int64)
    a, b = dg._projection_candidates_njit(order, proj, window)
    assert list(zip(a.tolist(), b.tolist())) == _loop_candidates(order, proj, window)


def test_more_projections_leave_only_the_real_pairs(monkeypatch):
    """Float32 noise columns plus two linear copies: eight projections leave the two copies as the only candidates, and the verdicts are those of three."""
    rng = np.random.default_rng(0)
    n, p = 20000, 600
    X = pd.DataFrame(rng.standard_normal((n, p), dtype=np.float32), columns=[f"x{i}" for i in range(p)], copy=False)
    X["cp"] = (2 * X["x5"] + 3).astype(np.float32)
    X["fl"] = (-X["x9"]).astype(np.float32)
    live = list(X.columns)
    tol = max(dg._COLLINEAR_TOL, 4.0 * float(np.finfo(np.float32).eps) * float(np.sqrt(n)))
    seen: list = []
    real = dg._projection_candidates_njit

    def _counted(order, proj, window):
        """The real search, its candidate count kept."""
        out = real(order, proj, window)
        seen.append((proj.shape[1], len(out[0])))
        return out

    monkeypatch.setattr(dg, "_projection_candidates_njit", _counted)
    hits = {}
    for q in (3, 8):
        monkeypatch.setattr(dg, "_STREAM_PROJECTIONS", q)
        hits[q] = dg._collinear_hits_streaming(X, live, n, tol)[1]
    assert hits[3] == hits[8] == {p: [5], p + 1: [9]}
    assert seen[1] == (8, 2) and seen[0][1] > 2
