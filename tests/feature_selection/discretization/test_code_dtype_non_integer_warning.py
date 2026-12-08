"""A non-integer requested code dtype is returned unchanged but no longer silently."""

import logging

import numpy as np

from mlframe.feature_selection.filters.discretization._code_dtype import _safe_code_dtype


def test_float_dtype_warns_and_passes_through(caplog):
    """The float dtype comes back as given and a WARNING is logged."""
    with caplog.at_level(logging.WARNING):
        out = _safe_code_dtype(200, np.float32)
    assert out is np.float32
    assert any(r.levelno == logging.WARNING and "not an integer dtype" in r.getMessage() for r in caplog.records)
