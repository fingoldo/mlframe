"""The full-content frame hash is the same digest whether the float columns are strided views of one matrix (digested from one scan of it) or separate arrays (each scanned alone)."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _mrmr_fingerprints as fp


def _frames(n=5000, k=70, seed=0):
    """The same data as one 2-D array (strided columns) and as separate contiguous columns, with a category and an int column added to both."""
    m = np.random.default_rng(seed).standard_normal((n, k)).astype(np.float32)
    names = [f"c{j}" for j in range(k)]
    one = pd.DataFrame(m, columns=names, copy=False)
    sep = pd.DataFrame({c: np.ascontiguousarray(m[:, j]) for j, c in enumerate(names)})
    for f in (one, sep):
        f["cat"] = pd.Categorical(np.arange(n) % 5)
        f["i"] = np.arange(n, dtype=np.int64)
    return one, sep


def test_digest_equal_for_strided_and_separate_columns():
    """Same data, different memory layout: the digest is one value."""
    one, sep = _frames()
    a = fp._full_named_frame_hash(one, None, fresh=True)
    b = fp._full_named_frame_hash(sep, None, fresh=True)
    assert a and a == b


def test_digest_changes_with_a_value():
    """One changed cell of a strided column changes the digest."""
    one, _sep = _frames()
    a = fp._full_named_frame_hash(one, None, fresh=True)
    one.iloc[123, 5] = one.iloc[123, 5] + 1.0
    assert fp._full_named_frame_hash(one, None, fresh=True) != a


def _reference_digest(views: list) -> str:
    """The column-by-column digest the hash must reproduce: each column's digest (a float32 / double-precision column's lanes from the shared scan of the column alone, any other
    column's digest of its contiguous bytes), then its name, dtype code and shape (and categories)."""
    from mlframe.feature_selection.filters._frame_column_scan import column_scan_digest

    h = fp.new_content_hasher()
    for name, vals, categories in views:
        vals = np.ascontiguousarray(vals)
        d = column_scan_digest(vals) if categories is None else None
        if d is None:
            col = fp.new_content_hasher()
            col.update(vals.data)
            d = col.digest()
        h.update(d)
        h.update(f"|{name}|{vals.dtype.str}|{vals.shape}".encode())
        if categories is not None:
            h.update(repr(categories).encode("utf-8"))
    return h.hexdigest()


def test_separate_columns_are_digested_on_the_hash_threads(monkeypatch):
    """A frame of separate contiguous float columns has each column scanned on the hash pool's threads, the other columns digested by their bytes, and the digest is the column-by-column
    one."""
    import threading

    rng = np.random.default_rng(4)
    views = [(f"s{j}", rng.standard_normal(2000).astype(np.float32), None) for j in range(150)]
    views += [(f"i{j}", np.arange(2000, dtype=np.int64) * j, None) for j in range(10)]
    views.append(("cat", np.arange(2000, dtype=np.int8), ["a", "b"]))
    threads = {"scan": set(), "bytes": set()}
    real_scan, real_bytes = fp._scan_digest, fp._column_digests

    def _scan(values):
        """Record the thread that scans a column."""
        threads["scan"].add(threading.current_thread().name)
        return real_scan(values)

    def _bytes(arrs):
        """Record the thread that digests a slice by its bytes."""
        threads["bytes"].add(threading.current_thread().name)
        return real_bytes(arrs)

    monkeypatch.setattr(fp, "_scan_digest", _scan)
    monkeypatch.setattr(fp, "_column_digests", _bytes)
    h = fp.new_content_hasher()
    fp._hash_column_views(h, views)
    assert h.hexdigest() == _reference_digest(views)
    for names in threads.values():
        assert names and all(t.startswith("mlframe-hash") for t in names), threads


def test_strided_columns_are_digested_from_one_scan_of_their_matrix(monkeypatch):
    """Strided columns of two matrices (one float32, one double precision, interleaved with a contiguous column) are digested from one scan of each matrix: no transposes, no column
    scanned alone but the contiguous one, and the digest is the column-by-column one."""
    from mlframe.feature_selection.filters import _fast_host_ops
    from mlframe.feature_selection.filters import _frame_column_scan as fcs

    rng = np.random.default_rng(1)
    a = rng.standard_normal((3000, 230)).astype(np.float32)
    b = rng.standard_normal((3000, 40))
    views = [(f"a{j}", a[:, j], None) for j in range(150)]
    views.append(("solo", np.ascontiguousarray(a[:, 0]), None))
    views += [(f"b{j}", b[:, j], None) for j in range(40)]
    views += [(f"a{j}", a[:, j], None) for j in range(150, 230)]
    scans, alone = [], []
    real_matrix, real_digest = fcs.scan_matrix, fp._scan_digest

    def _matrix(M, *rest, **_kwargs):
        """Record the scanned matrix."""
        scans.append(M.shape)
        return real_matrix(M, *rest, **_kwargs)

    def _alone(values):
        """Record a column scanned on its own."""
        alone.append(values.shape)
        return real_digest(values)

    def _no_transpose(*_a, **_k):
        """The tiled transpose of the byte-digest path."""
        raise AssertionError("a float column was transposed")

    monkeypatch.setattr(fcs, "scan_matrix", _matrix)
    monkeypatch.setattr(fp, "_scan_digest", _alone)
    monkeypatch.setattr(_fast_host_ops, "rows_of_columns", _no_transpose)
    h = fp.new_content_hasher()
    fp._hash_column_views(h, views)
    assert h.hexdigest() == _reference_digest(views)
    assert sorted(scans) == [(3000, 40), (3000, 230)] and alone == [(3000,)]
