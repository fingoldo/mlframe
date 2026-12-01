"""Dtype tests of frame columns that accept the pandas extension dtypes."""

from __future__ import annotations

from typing import Any

import numpy as np


def is_number_dtype(dtype: Any) -> bool:
    """``np.issubdtype(dtype, np.number)`` that answers ``False`` for a dtype numpy cannot interpret (pandas ``category``, ``string``, ``period``): ``np.issubdtype`` raises ``TypeError`` on those, which took
    a whole stage down whenever the frame held one categorical column. A pandas nullable integer or float dtype is numeric."""
    try:
        return bool(np.issubdtype(dtype, np.number))
    except TypeError:
        numpy_dtype = getattr(dtype, "numpy_dtype", None)
        return numpy_dtype is not None and bool(np.issubdtype(numpy_dtype, np.number))


__all__ = ["is_number_dtype"]
