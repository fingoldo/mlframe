"""12-F12 / 12-F13: missing values are imputed or dropped loudly, never zero-filled; a cached bed is verified and decompressed once per file state."""

import logging

import numpy as np
import pandas as pd

from mlframe.feature_selection._benchmarks.fs_hybrid import _real_beds as rb
from mlframe.feature_selection._benchmarks.fs_hybrid import _realdata_cache as rc


def test_missing_cells_get_the_column_median_not_zero(caplog):
    """A column with a few NaN gets its median; a mostly-missing column is dropped; both are logged."""
    frame = pd.DataFrame({"a": [10.0, 20.0, np.nan, 40.0, 50.0, 60.0], "b": [np.nan, np.nan, np.nan, np.nan, 1.0, 2.0], "c": ["x", "1", "2", "3", "4", "5"]})
    with caplog.at_level(logging.WARNING, logger=rb.logger.name):
        out = rb._impute_missing(frame.apply(pd.to_numeric, errors="coerce"))
    assert "b" not in out.columns
    assert out.loc[2, "a"] == 40.0  # median of the observed values, not 0.0
    assert out.loc[0, "c"] == 3.0
    assert "dropping" in caplog.text and "imputing" in caplog.text


def test_float_matrix_keeps_missing_as_nan():
    """The cache writer keeps NaN and turns infinities into NaN instead of 0.0."""
    frame = pd.DataFrame({"a": [1.0, np.nan, np.inf], "b": ["u", "2", "3"]})
    arr = rc._to_float_matrix(frame)
    assert np.isnan(arr[1, 0]) and np.isnan(arr[2, 0]) and np.isnan(arr[0, 1])


def test_load_cached_verifies_once_and_returns_read_only_data(tmp_path, monkeypatch):
    """A second load reuses the verified arrays (no second hash); the cached matrix cannot be written through the returned frame."""
    matrix = np.arange(12, dtype=np.float64).reshape(4, 3)
    staging = tmp_path / "bed.npz"
    np.savez_compressed(tmp_path / "bed", X=matrix, y=np.array([0, 1, 0, 1], dtype=np.int8), columns=np.asarray(["a", "b", "c"]))
    import json

    (tmp_path / "bed.json").write_text(json.dumps({"sha256": rc._sha256_of(staging)}), encoding="utf-8")
    calls = []
    real = rc._sha256_of
    monkeypatch.setattr(rc, "_sha256_of", lambda p: calls.append(1) or real(p))
    x1, y1, _ = rc.load_cached("bed", tmp_path)
    x2, y2, _ = rc.load_cached("bed", tmp_path)
    assert len(calls) == 1 and x1.equals(x2) and np.array_equal(y1, y2)
    assert not x2.to_numpy().flags.writeable
