"""Shared best-effort float coercion for chart data prep (``shap_panels.py`` / ``pdp_ice.py``):
independently duplicated across those modules, consolidated here so a fix can't silently drift
out of sync across copies.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def coerce_float_2d(vals: np.ndarray) -> np.ndarray:
    """Best-effort 2-D float64 view of a (possibly mixed / string / categorical) value matrix.

    Numeric columns pass through; a non-numeric column is label-encoded (``pd.factorize``) to
    category codes so downstream plotting still has usable spread instead of a hard crash on
    ``could not convert string to float``.
    """
    vals = np.asarray(vals)
    if vals.ndim == 1:
        vals = vals.reshape(-1, 1)
    if vals.dtype.kind in "fiub":
        return vals.astype(np.float64)
    import pandas as pd

    out = np.empty(vals.shape, dtype=np.float64)
    for j in range(vals.shape[1]):
        col = vals[:, j]
        try:
            out[:, j] = col.astype(np.float64)
        except (ValueError, TypeError):
            codes, _ = pd.factorize(pd.Series(col).astype("string"), use_na_sentinel=True)
            # factorize returns -1 for missing; map that to NaN so downstream plotting drops it rather than plotting a
            # spurious -1 category.
            out[:, j] = np.where(codes < 0, np.nan, codes).astype(np.float64)
    return out


#: Rows probed when deciding whether an object column holds non-scalar (list / array) elements: the probe is a Python-level scan, so it must not be O(n) (20-F22, 20-F24).
UNHASHABLE_PROBE_ROWS: int = 1000


def holds_non_scalar_elements(values: Any, probe_rows: int = UNHASHABLE_PROBE_ROWS) -> bool:
    """True when the first ``probe_rows`` non-null elements of a pandas object ``values`` include a list, tuple or ndarray (an embedding column that cannot be categorised).

    Scanning the whole column cost one ``isinstance`` call per row per object column (about 200M calls for 10M rows x 20 columns); a column of such elements is uniform in practice, so a bounded probe decides it.
    """
    sample = values.dropna().iloc[:probe_rows]
    return any(isinstance(v, (list, tuple, np.ndarray)) for v in sample)
