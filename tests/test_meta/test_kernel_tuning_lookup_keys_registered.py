"""Every kernel-tuning cache key that production code reads must be one something writes.

A dispatcher that calls ``cache.lookup("some_key")`` for a key nothing ever writes always gets a miss and silently stays on its conservative default: ``_fe_batch_dispatch`` read ``fe_batch_backend`` for
months while the device was 7 to 11 times faster than the numba path it kept choosing (CT11-122). The scan is static (AST). A key counts as written when it is a literal ``kernel_name=`` of a
``kernel_tuner(...)`` registration, the literal first argument of a cache write (``update`` / ``record`` / ``put`` / ``set_regions`` / ``get_or_tune``), or any string literal of the auto-tune sweep package
``_benchmarks/kernel_tuning_cache``. The keys that are read but written by nothing today are a debt ratchet (``_kernel_tuning_unwritten_keys_baseline.json``, tracker OP11-15): the list may only shrink, a
new unwritten read fails at once, and a key that became written or is no longer read must leave the list.
"""

from __future__ import annotations
from py_ci_shared._core import walk

from tests.test_meta._scan_guard import assert_scanned_enough
from tests.test_meta._gates_pass import pass_scan, text_of, tree_of
from tests.test_meta._repo_files import repo_files

import ast
import os
import re
from functools import cache
from pathlib import Path

import pytest

import orjson

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

SRC = Path(__file__).resolve().parents[2] / "src"
BASELINE = Path(__file__).with_name("_kernel_tuning_unwritten_keys_baseline.json")
_WRITE_METHODS = ("update", "record", "put", "set_regions", "store", "save_regions", "write", "get_or_tune")


def _py_files() -> list[Path]:
    """Production python files (no caches)."""
    return [p for p in repo_files(SRC) if "__pycache__" not in p.parts]


def _literal(node: ast.AST) -> str | None:
    """The string value of a literal node, else None."""
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


# A module can hold a finding only if its text has a ``kernel_name`` keyword or a method call whose first argument starts with a string literal.
_CANDIDATE = re.compile(r"kernel_name|\.\s*(?:lookup|" + "|".join(_WRITE_METHODS) + r")\s*\((?:\s|\(|#[^\n]*)*[rRuU]{0,2}[\"']")


_SWEEP_PREFIX = str(SRC / "mlframe" / "feature_selection" / "_benchmarks" / "kernel_tuning_cache") + os.sep


def _scanned_files() -> list[Path]:
    """:func:`_py_files`, with the vacuity floor."""
    files = _py_files()
    assert_scanned_enough(len(files), "src/mlframe")
    return files


def _keys_in(path: Path) -> "tuple[list[tuple[str, str]], set[str]]":
    """``([(lookup key, file:line)], {written keys})`` of one file."""
    lookups: list[tuple[str, str]] = []
    written: set[str] = set()
    in_sweeps = str(path).startswith(_SWEEP_PREFIX)
    if not in_sweeps and not _CANDIDATE.search(text_of(path)):
        return lookups, written
    for node in walk(tree_of(path)):
        if in_sweeps and (lit := _literal(node)):
            written.add(lit)
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "kernel_name" and (name := _literal(kw.value)):
                written.add(name)
        func = node.func
        if not (isinstance(func, ast.Attribute) and node.args and (key := _literal(node.args[0]))):
            continue
        if func.attr == "lookup":
            lookups.append((key, f"{path.relative_to(SRC)}:{node.lineno}"))
        elif func.attr in _WRITE_METHODS:
            written.add(key)
    return lookups, written


_KEYS = pass_scan(_scanned_files, _keys_in)


@cache
def _scan() -> tuple[dict[str, list[str]], set[str]]:
    """``({lookup key: [file:line, ...]}, {written keys})`` over ``src``, merged from the shared pass: do not mutate it."""
    lookups: dict[str, list[str]] = {}
    written: set[str] = set()
    for file_lookups, file_written in _KEYS.results().values():
        for key, site in file_lookups:
            lookups.setdefault(key, []).append(site)
        written |= file_written
    return lookups, written


def _unwritten() -> dict[str, list[str]]:
    """The keys production code reads that nothing writes, with their read sites."""
    lookups, written = _scan()
    return {key: sites for key, sites in lookups.items() if key not in written}


def test_no_new_cache_key_is_read_without_a_writer():
    """A dispatcher may not read a tuning-cache key nothing writes (a permanent silent miss), except the ratcheted debt."""
    known = set(orjson.loads(BASELINE.read_bytes())["keys"])
    new = {key: sites for key, sites in _unwritten().items() if key not in known}
    assert not new, f"cache keys read by production code that no kernel_tuner / cache write / sweep produces: {new}"


def test_baseline_only_shrinks():
    """A baseline key that is now written, or no longer read, must be removed; the list never grows by hand."""
    known = set(orjson.loads(BASELINE.read_bytes())["keys"])
    still = set(_unwritten())
    stale = sorted(known - still)
    assert not stale, f"baseline keys that are written or no longer read (remove them): {stale}"


def test_known_dead_keys_stay_gone():
    """The key the FE batch dispatcher used to read in vain is not read again."""
    lookups, _written = _scan()
    assert "fe_batch_backend" not in lookups


def test_the_text_prefilter_keeps_every_call_shape_the_walk_reads():
    """Every spelling of a lookup, a write and a ``kernel_name`` keyword that the AST walk would record is a candidate; a call without a literal key is not."""
    candidates = (
        'cache.lookup("k", n=1)',
        "cache.lookup('k')",
        'self.cache . update ( "k", regions)',
        'c.record(\n    "k",\n)',
        'c.put(( "k"), v)',
        'c.store(  # why\n    "k", v)',
        'c.get_or_tune(r"k", fn)',
        'kernel_tuner(kernel_name="k")',
    )
    for text in candidates:
        assert _CANDIDATE.search(text), text
        assert any(isinstance(n, ast.Call) for n in walk(ast.parse(text))), text  # one-parse-ok: synthetic source
    for text in ("cache.lookup(key)", "d.update(other)", "f.write(data)", "x = foo(1)"):
        assert not _CANDIDATE.search(text), text
