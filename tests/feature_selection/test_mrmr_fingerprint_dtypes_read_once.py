"""The X fingerprint reads the pandas ``dtypes`` Series once and keys every column on the same dtype string the per-label read gave (duplicate labels keep that read)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _mrmr_fingerprints as F


class _CountingFrame(pd.DataFrame):
    """A frame that counts its ``dtypes`` reads."""

    reads = 0

    @property
    def _constructor(self):
        """Derived frames stay counting frames."""
        return _CountingFrame

    @property
    def dtypes(self):
        """The parent's dtypes, counted."""
        type(self).reads += 1
        return super().dtypes


def _mixed_frame(n: int = 300) -> pd.DataFrame:
    """Float32, float64, int, bool, category and object columns."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "a": rng.standard_normal(n).astype(np.float32),
            "b": rng.standard_normal(n),
            "c": rng.integers(0, 9, n),
            "d": rng.integers(0, 2, n).astype(bool),
            "e": pd.Categorical(rng.choice(["x", "y", "z"], n)),
            "f": rng.choice(["p", "q"], n).astype(object),
        }
    )


def _payload_of(monkeypatch: pytest.MonkeyPatch, X) -> bytes:
    """The first bytes the fingerprint hashes: the schema part (names, row count and dtype tuple)."""
    seen: list = []
    real = F.new_content_hasher

    class _Capture:
        """The real content hasher, the first input it is fed kept."""

        def __init__(self) -> None:
            """Wrap a fresh hasher."""
            self._h = real()
            seen.append(None)

        def update(self, data) -> None:
            """Keep the first input and hash it."""
            if seen[-1] is None:
                seen[-1] = bytes(data)
            self._h.update(data)

        def hexdigest(self) -> str:
            """The wrapped hasher's digest."""
            return self._h.hexdigest()

    monkeypatch.setattr(F, "new_content_hasher", _Capture)
    F._mrmr_compute_x_fingerprint(X)
    monkeypatch.setattr(F, "new_content_hasher", real)
    assert len(seen) == 1
    return seen[0]


def _reads_of(monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame) -> "tuple[int, bytes]":
    """``dtypes`` reads of one fingerprint of ``frame`` and the bytes it hashes."""
    X = _CountingFrame(frame)
    _CountingFrame.reads = 0
    payload = _payload_of(monkeypatch, X)
    return _CountingFrame.reads, payload


def test_dtypes_reads_do_not_grow_with_the_columns_and_key_as_the_per_label_read(monkeypatch):
    """As many ``dtypes`` reads for 60 columns as for 6 (the per-label read made one a column), and the key holds the per-label read's dtype tuple."""
    narrow = _mixed_frame()
    wide = pd.concat([narrow.add_suffix(f"_{k}") for k in range(10)], axis=1)
    reads_narrow, _ = _reads_of(monkeypatch, narrow)
    reads_wide, payload = _reads_of(monkeypatch, wide)
    assert reads_wide == reads_narrow <= 3
    expected = tuple((str(c), F._canonicalise_dtype_str(wide.dtypes[c])) for c in wide.columns)
    assert repr(expected).encode() in payload


def test_duplicate_labels_keep_the_per_label_read(monkeypatch):
    """With a repeated name each label read returns a Series of dtypes, and the key keeps that."""
    X = _mixed_frame()
    X.columns = ["a", "b", "a", "d", "e", "f"]
    dts = X.dtypes
    expected = tuple((str(c), F._canonicalise_dtype_str(dts[c])) for c in X.columns)
    assert repr(expected).encode() in _payload_of(monkeypatch, X)


def test_a_dtype_change_changes_the_fingerprint():
    """Two frames that differ only in one column's dtype do not share a fingerprint."""
    X = _mixed_frame()
    Y = X.copy()
    Y["c"] = Y["c"].astype(np.int32)
    assert F._mrmr_compute_x_fingerprint(X) != F._mrmr_compute_x_fingerprint(Y)
    assert F._mrmr_compute_x_fingerprint(X) == F._mrmr_compute_x_fingerprint(X.copy())


def _float_frame(n: int = 500, m: int = 40) -> pd.DataFrame:
    """A one-block float32 frame over a row-major matrix, with a NaN and an inf."""
    A = np.random.default_rng(1).standard_normal((n, m)).astype(np.float32)
    A[3, 2], A[7, 5] = np.nan, np.inf
    return pd.DataFrame(A, columns=[f"c{j}" for j in range(m)], copy=False)


def _mixed_blocks_frame() -> pd.DataFrame:
    """The profiled layout: a wide float32 block, int8 columns added one at a time, a categorical and a float32 column added last."""
    X = _float_frame()
    rng = np.random.default_rng(2)
    for k in range(3):
        X[f"i{k}"] = rng.integers(0, 20, len(X)).astype(np.int8)
    X["cat"] = pd.Categorical(rng.integers(0, 5, len(X)).astype(str))
    X["late"] = rng.standard_normal(len(X)).astype(np.float32)
    return X


@pytest.mark.parametrize("make", [_float_frame, _mixed_blocks_frame])
def test_block_samples_hash_as_the_per_column_samples(monkeypatch, make):
    """The block gather ran for the wide block's columns and the fingerprint equals the one the per-column samples give."""
    X = make()
    got: list = []
    real = F._block_row_samples

    def _spy(frame, positions):
        """The real block samples, kept."""
        out = real(frame, positions)
        got.append(out)
        return out

    monkeypatch.setattr(F, "_block_row_samples", _spy)
    fast = F._mrmr_compute_x_fingerprint(X)
    assert len(got) == 1 and set(range(40)) <= set(got[0])
    assert "cat" not in [X.columns[j] for j in got[0]]
    monkeypatch.setattr(F, "_block_row_samples", lambda frame, positions: {})
    assert F._mrmr_compute_x_fingerprint(X) == fast


@pytest.mark.parametrize("kind", ["object", "nullable", "getitem_override"])
def test_other_frames_take_the_per_column_samples(kind):
    """Object or extension columns, or a frame class reading its own columns: no block gather."""
    X = _float_frame()
    if kind == "object":
        X = X.astype(object)
    elif kind == "nullable":
        X = X.fillna(0).replace(np.inf, 0).round().astype("Int64")
    else:

        class _Own(pd.DataFrame):
            """Reads its columns through its own ``__getitem__``."""

            def __getitem__(self, key):
                return super().__getitem__(key)

        X = _Own(X)
    assert F._block_row_samples(X, np.arange(0, 500, 7)) == {}
