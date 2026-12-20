"""The full-content frame hash is the same digest whether the float columns are strided views of one matrix (hashed through tiled-transpose blocks) or separate arrays."""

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
    """The column-by-column digest the chunked hash must reproduce: each column's digest of its contiguous bytes, then its name, dtype code and shape (and categories)."""
    h = fp.new_content_hasher()
    for name, vals, categories in views:
        vals = np.ascontiguousarray(vals)
        col = fp.new_content_hasher()
        col.update(vals.data)
        h.update(col.digest())
        h.update(f"|{name}|{vals.dtype.str}|{vals.shape}".encode())
        if categories is not None:
            h.update(repr(categories).encode("utf-8"))
    return h.hexdigest()


def test_separate_columns_are_digested_on_the_hash_threads(monkeypatch):
    """A frame of separate contiguous columns (no transpose) has its column digests made on the hash pool's threads, and the digest is the column-by-column one."""
    import threading

    rng = np.random.default_rng(4)
    views = [(f"s{j}", rng.standard_normal(2000).astype(np.float32), None) for j in range(150)]
    views.append(("cat", np.arange(2000, dtype=np.int8), ["a", "b"]))
    threads = set()
    real = fp._column_digests

    def spy(arrs):
        """Record the thread that digests a slice."""
        threads.add(threading.current_thread().name)
        return real(arrs)

    monkeypatch.setattr(fp, "_column_digests", spy)
    h = fp.new_content_hasher()
    fp._hash_column_views(h, views)
    assert h.hexdigest() == _reference_digest(views)
    assert threads and all(t.startswith("mlframe-hash") for t in threads)


def test_the_pipelined_chunks_give_the_column_by_column_digest(monkeypatch):
    """Several strided chunks (a ragged last one, a contiguous column and a float64 run between them) go through the two-buffer pipeline: the transposes run on its worker thread and
    the digest is the column-by-column one."""
    import threading

    from mlframe.feature_selection.filters import _fast_host_ops

    rng = np.random.default_rng(1)
    a = rng.standard_normal((3000, 230)).astype(np.float32)
    b = rng.standard_normal((3000, 40))
    views = [(f"a{j}", a[:, j], None) for j in range(150)]
    views.append(("solo", np.ascontiguousarray(a[:, 0]), ["x", "y"]))
    views += [(f"b{j}", b[:, j], None) for j in range(40)]
    views += [(f"a{j}", a[:, j], None) for j in range(150, 230)]
    seen = []
    orig = _fast_host_ops.rows_of_columns

    def _spy(columns, out=None):
        """Record the thread and the buffer reuse of each transpose."""
        seen.append((threading.current_thread() is threading.main_thread(), out is not None))
        return orig(columns, out=out)

    monkeypatch.setattr(_fast_host_ops, "rows_of_columns", _spy)
    h = fp.new_content_hasher()
    fp._hash_column_views(h, views)
    assert h.hexdigest() == _reference_digest(views)
    assert len(seen) == 3 and all(not main and reused for main, reused in seen), seen  # chunks 0, 1 and 3 are strided runs; 2 is mixed, 4 is short
