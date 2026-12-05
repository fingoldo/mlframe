"""The device modular-candidate pool reads its source columns from the frame store and gives the codes the upload path gives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_frame_device_store as store
from mlframe.feature_selection.filters import _modular_codes_gpu as modular


def _frame(n: int = 6000, p: int = 6) -> pd.DataFrame:
    """Float32 source columns of one block (strided views of the frame)."""
    rng = np.random.default_rng(2)
    return pd.DataFrame(rng.uniform(0.0, 1000.0, (n, p)).astype(np.float32), columns=[f"t{j}" for j in range(p)])


def _run(X: pd.DataFrame) -> "tuple[list, np.ndarray, np.ndarray]":
    """The pool's names, codes and counts for the periods below; the test is skipped when the device path declines the frame."""
    got = modular.modular_family_codes_gpu(X, list(X.columns), (24.0, 168.0), 10, family_elements=10**9)
    if got is None:
        pytest.skip("the device modular pool is not available on this host")
    return got


def test_codes_equal_and_the_second_pass_sends_no_source_columns(monkeypatch):
    """Same names, codes and counts with the store off and on; with the store on a second pass over the frame does not copy a source block to the device."""
    X = _frame()
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "0")
    want = _run(X)
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    first = _run(X)
    sent: list = []
    real = cp.asarray

    def counting(obj, *a, **k):
        """Record the shapes of the 2-D host blocks copied to the device."""
        if isinstance(obj, np.ndarray) and obj.ndim == 2:
            sent.append(obj.shape)
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    second = _run(X)
    for got in (first, second):
        assert got[0] == want[0]
        np.testing.assert_array_equal(got[1], want[1])
        np.testing.assert_array_equal(got[2], want[2])
    assert not any(s[1] == len(X) for s in sent), sent
    store.clear_frame_store()
