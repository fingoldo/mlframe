"""Fingerprints of a frame built from a 2-D array read its matrix in place.

The strided signature gathers the sampled rows of the matrix columns together and keeps its digest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _mrmr_fingerprints as fp
from mlframe.feature_selection.filters._content_hasher import new_content_hasher


def _frame(seed=0, n=3000, p=40):
    """A float32 frame over one row-major matrix, plus an int8 column and a categorical, as the profiling frames are built."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.standard_normal((n, p), dtype=np.float32), columns=[f"x{i}" for i in range(p)], copy=False)
    df["i0"] = rng.integers(0, 20, n).astype(np.int8)
    df["c0"] = pd.Categorical(rng.integers(0, 5, n).astype(str))
    return df


def _reference_signature(df):
    """The signature digest as the column-by-column loop computes it, with the signature's own content hasher."""
    n = df.shape[0]
    rows = np.asarray([int(i * (n - 1) / 1023) for i in range(1024)], dtype=np.int64)
    h = new_content_hasher()
    for name in df.columns:
        vals = fp._column_values(df, name, rows)
        h.update(repr(vals.tolist()).encode("utf-8") if vals.dtype == object else np.ascontiguousarray(vals).view(np.uint8).data)
    return h.digest()


def test_signature_digest_unchanged():
    """The sampled-rows digest of a mixed frame over a row-major matrix equals the per-column reference, and the matrix columns were gathered in one block."""
    df = _frame()
    assert fp._single_block_matrix(df) is None  # the mixed frame takes the per-column path
    assert len(fp._matrix_column_samples(df, list(df.columns), np.arange(5, dtype=np.int64))) == 40
    assert fp._named_frame_signature(df, tuple(df.columns))[2] == _reference_signature(df)
