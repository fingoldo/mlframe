"""The fused block scan of the degenerate-column audit gives the verdicts of the per-column scan, item for item, and runs for the wide float blocks of a pandas frame."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _mrmr_degenerate as dg


def _frame(dtype, n: int = 3000, p: int = 60) -> pd.DataFrame:
    """A wide block with every verdict inside it, plus int8, categorical and late float columns, one of them a copy of a block column."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, p)).astype(dtype)  # edited before the frame is built: pandas hands out a read-only view of its block
    A[:, 3] = 2.0  # constant
    A[:, 6] = np.nan  # all NaN
    A[:, 9] = A[:, 1]  # duplicate inside the block
    A[::7, 12] = np.inf  # infinities: not finite, not constant
    A[:, 15] = 0.0
    A[::2, 15] = -0.0  # constant as floats, different bytes
    A[: n // 2, 18] = np.nan
    A[n // 2 :, 18] = 4.0  # constant beside NaN
    A[:, 21] = np.nan
    A[5, 21] = 1.0  # one non-NaN value
    X = pd.DataFrame(A, columns=[f"x{i}" for i in range(p)], copy=False)
    for k in range(3):
        X[f"i{k}"] = rng.integers(0, 20, n).astype(np.int8)
    X["i9"] = X["i0"].to_numpy().copy()
    X["cat"] = pd.Categorical(rng.integers(0, 5, n).astype(str))
    X["late"] = A[:, 2].copy()  # a block column's copy outside the block
    X["late_nan"] = np.full(n, np.nan, dtype=dtype)
    return X


def _audit(X, fused: bool, monkeypatch) -> dict:
    """The audit with or without the fused block scan (the scan only: the collinearity pass is the Gram one at this width)."""
    if not fused:
        monkeypatch.setattr(dg, "_fused_block_scan", lambda frame: {})
    out = dg.audit_degenerate_columns(X)
    monkeypatch.undo()
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_scan_gives_the_per_column_verdicts(dtype, monkeypatch):
    """Same verdicts in the same order, the duplicate across the block boundary included."""
    X = _frame(dtype)
    ran: list = []
    real = dg._fused_block_scan

    def _spy(frame):
        """The real scan, its result kept."""
        out = real(frame)
        ran.append(out)
        return out

    monkeypatch.setattr(dg, "_fused_block_scan", _spy)
    fused = dg.audit_degenerate_columns(X)
    monkeypatch.undo()
    assert len(ran) == 1 and set(range(60)) <= set(ran[0])
    assert list(fused.items()) == list(_audit(X, False, monkeypatch).items())
    assert fused["x3"] == fused["x15"] == fused["x18"] == fused["x21"] == "constant"  # one non-NaN value is a constant column, as before
    assert fused["x6"] == fused["late_nan"] == "all_nan"
    assert fused["x9"] == "duplicate_of:x1" and fused["late"] == "duplicate_of:x2" and fused["i9"] == "duplicate_of:i0"
    assert "x12" not in fused


def test_a_column_major_block_takes_the_fused_scan_with_the_row_major_keys(monkeypatch):
    """A column-major block (each column contiguous, the rows strided) is scanned by the fused pass too: the same verdicts as the per-column scan and the keys of its row-major copy."""
    X = _frame(np.float32)
    A = np.asfortranarray(X[[f"x{i}" for i in range(60)]].to_numpy())
    F = pd.DataFrame(A, columns=[f"x{i}" for i in range(60)], copy=False)
    assert not F._mgr.blocks[0].values.T.flags.c_contiguous
    fused = dg._fused_block_scan(F)
    assert set(fused) == set(range(60))
    row_major = dg._fused_block_scan(pd.DataFrame(np.ascontiguousarray(A), columns=list(F.columns), copy=False))
    assert fused == row_major
    assert list(dg.audit_degenerate_columns(F).items()) == list(_audit(F, False, monkeypatch).items())


def test_other_layouts_take_the_per_column_scan():
    """A narrow block, duplicate names or a non-frame input give no fused result."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((500, 40)).astype(np.float32)
    names = [f"c{j}" for j in range(40)]
    assert dg._fused_block_scan(pd.DataFrame(A[:, :8], columns=names[:8], copy=False)) == {}
    dup = pd.DataFrame(A, columns=[*names[:39], "c0"], copy=False)
    assert dg._fused_block_scan(dup) == {}
    assert dg._fused_block_scan(A) == {}


def test_lanes_key_matches_a_block_column():
    """A column scanned alone gets the key its byte-identical copy in a block gets."""
    X = _frame(np.float32)
    fused = dg._fused_block_scan(X)
    alone = dg._lanes_key(X["x2"].to_numpy().copy())
    assert fused[2][1] == alone
