"""29-F13: the store reuses its parsed rows until the file changes, and a benchmark sweep writes the store once."""

import pytest

pytest.importorskip("pyarrow")

from mlframe.utils._param_oracle_store import _ParquetStore


def _row(fn="f", combo="{}", v=1.0):
    """Row."""
    return {"schema_version": 1, "fn_name": fn, "host": "h", "fp_bucket_json": "{}", "param_combo_json": combo, "objective_json": f'{{"elapsed_s": {v}}}', "n_obs": 1, "ts": "t"}


def test_read_is_cached_until_the_file_changes(tmp_path, monkeypatch):
    """Test read is cached until the file changes."""
    import pyarrow.parquet as pq

    store = _ParquetStore(str(tmp_path / "s.parquet"))
    store.append([_row(combo="a")])
    calls = []
    real = pq.read_table
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = store.read_rows()
    second = store.read_rows()
    assert first == second and len(calls) == 1
    second[0]["fn_name"] = "mutated"  # callers get their own dicts
    assert store.read_rows()[0]["fn_name"] == "f"
    store.append([_row(combo="b")])  # an append moves the stamp
    assert {r["param_combo_json"] for r in store.read_rows()} == {"a", "b"}


def test_foreign_write_is_seen(tmp_path):
    """Test foreign write is seen."""
    path = str(tmp_path / "s.parquet")
    a, b = _ParquetStore(path), _ParquetStore(path)
    a.append([_row(combo="a")])
    assert len(a.read_rows()) == 1
    b.append([_row(combo="b")])
    assert len(a.read_rows()) == 2


def test_benchmark_appends_once(tmp_path, monkeypatch):
    """Test benchmark appends once."""
    from mlframe.utils import _param_oracle as po

    oracle = po.ParamOracle(param_space={"k": [1, 2, 3]}, store_path=str(tmp_path / "o.parquet"), fingerprint_fn=lambda a, kw: {"n": 10})
    appends = []
    real = oracle.store.append
    monkeypatch.setattr(oracle.store, "append", lambda rows: appends.append(len(rows)) or real(rows))
    res = oracle.benchmark(lambda x, k: x * k, args=(2,))
    assert len(res) == 3 and appends == [3]
    assert len(oracle.store.read_rows()) == 3
