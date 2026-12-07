"""The parsed jit facts of a source file persist between processes and are used only while the file's (mtime, size) still matches."""

from __future__ import annotations

import os

import orjson
import pytest

from mlframe import _numba_cache_deps as deps


@pytest.fixture()
def fresh_state(monkeypatch, tmp_path):
    """Empty in-process memos and a temp JSON file for the persisted facts."""
    target = tmp_path / "facts.json"
    monkeypatch.setenv(deps._FACTS_FILE_ENV, str(target))
    monkeypatch.setattr(deps, "_FACTS", {})
    monkeypatch.setattr(deps, "_FACTS_ON_DISK", {})
    monkeypatch.setattr(deps, "_FACTS_DISK_LOADED", False)
    monkeypatch.setattr(deps, "_FACTS_DISK_DIRTY", False)
    monkeypatch.setattr(deps.atexit, "register", lambda *a, **k: None)
    return target


def _write(path, body):
    """Write a small module under the tracked package directory name."""
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_facts_saved_then_read_back_without_parsing_the_file(fresh_state, tmp_path, monkeypatch):
    """A second process (fresh memos) gets the facts from the JSON file and does not run the regex scan of the source."""
    src = _write(tmp_path / "kern.py", "from numba import njit\n\n@njit\ndef k(x):\n    return x\n")
    first = deps._facts(src)
    assert first is not None and first.jit_names == frozenset({"k"})
    deps._save_facts_to_disk()
    assert fresh_state.exists()
    monkeypatch.setattr(deps, "_FACTS", {})
    monkeypatch.setattr(deps, "_FACTS_ON_DISK", {})
    monkeypatch.setattr(deps, "_FACTS_DISK_LOADED", False)
    monkeypatch.setattr(deps, "_JIT_DECORATOR_RE", None)  # a parse would raise on the None pattern
    again = deps._facts(src)
    assert again == first


def test_an_edited_file_is_parsed_again(fresh_state, tmp_path):
    """Changing the file changes its (mtime, size): the stored entry is ignored and the new jit name appears."""
    src = _write(tmp_path / "kern2.py", "from numba import njit\n\n@njit\ndef a(x):\n    return x\n")
    deps._facts(src)
    deps._save_facts_to_disk()
    _write(tmp_path / "kern2.py", "from numba import njit\n\n@njit\ndef a(x):\n    return x\n\n@njit\ndef b(x):\n    return x\n")
    os.utime(src, (1_000_000_000, 1_000_000_000))
    deps._FACTS.clear()
    deps._FACTS_ON_DISK.clear()
    deps._FACTS_DISK_LOADED = False
    again = deps._facts(src)
    assert again is not None and again.jit_names == frozenset({"a", "b"})


def test_the_switch_turns_persistence_off(fresh_state, tmp_path, monkeypatch):
    """With the variable set to 0 no file is written."""
    monkeypatch.setenv(deps._FACTS_FILE_ENV, "0")
    src = _write(tmp_path / "kern3.py", "from numba import njit\n\n@njit\ndef c(x):\n    return x\n")
    deps._facts(src)
    deps._save_facts_to_disk()
    assert deps._facts_file() is None
    assert not fresh_state.exists()


def test_a_malformed_file_is_ignored(fresh_state, tmp_path):
    """Garbage in the JSON file never raises: the source is parsed as before."""
    fresh_state.write_bytes(orjson.dumps({"x": 1}) + b"junk")
    src = _write(tmp_path / "kern4.py", "from numba import njit\n\n@njit\ndef d(x):\n    return x\n")
    got = deps._facts(src)
    assert got is not None and got.jit_names == frozenset({"d"})
