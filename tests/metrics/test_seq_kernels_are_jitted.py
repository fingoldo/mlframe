"""Audit 34-F1: every ``_fast_*_seq`` kernel must be numba-compiled (expose ``py_func``)."""

from __future__ import annotations

import numba

from mlframe.metrics.regression import _regression_metrics as m


def test_seq_kernels_are_jitted() -> None:
    """``_fast_mae_seq`` was a plain Python loop; all sequential kernels must expose ``.py_func``."""
    names = [n for n in dir(m) if n.startswith("_fast_") and n.endswith("_seq")]
    assert "_fast_mae_seq" in names
    for n in names:
        # With NUMBA_DISABLE_JIT=1 the kernels are plain Python by design and carry no py_func.
        if not numba.config.DISABLE_JIT:
            assert hasattr(getattr(m, n), "py_func"), n
