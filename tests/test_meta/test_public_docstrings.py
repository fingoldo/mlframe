"""E1 — meta-test that the set of public symbols WITHOUT a docstring doesn't grow.

Snapshot-style: the baseline captures the current state on first run. A future commit that adds a new public ``def`` / ``class`` without a docstring fails the
test. Removing a symbol from the missing-docstring list (i.e. adding a docstring) is silent (and a refresh prompt is printed for the user to commit). This lets
the codebase grow toward full coverage without blocking unrelated work on a 100+-item cleanup.

Refresh after intentionally accepting more missing docstrings (rare):

  pytest tests/test_meta/test_public_docstrings.py --refresh-docstring-baseline
"""

from __future__ import annotations

import ast
import orjson
import sys
from pathlib import Path

import pytest

from tests.test_meta._gates_pass import pass_scan, tree_of
from tests.test_meta._repo_files import PACKAGE_DIR, repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it


MLFRAME_DIR = PACKAGE_DIR
_BASELINE_PATH = Path(__file__).resolve().parent / "_docstring_baseline.json"

_EXEMPT_FILES = {"version.py", "__init__.py", "__main__.py"}
_EXEMPT_PATH_FRAGMENTS = ("__pycache__", "tests", "legacy", "profiling", "explore", "_benchmarks")


def _refresh_requested() -> bool:
    """True if ``--refresh-docstring-baseline`` was passed on the pytest command line."""
    return "--refresh-docstring-baseline" in sys.argv


def _has_docstring(node) -> bool:
    """True if ``node``'s first body statement is a string-literal docstring."""
    if not getattr(node, "body", None):
        return False
    first = node.body[0]
    return isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)


def _public_top_level_nodes(path: Path):
    """Yield every public (non-underscore) top-level function/class def in ``path``."""
    tree = tree_of(path)
    if tree is None:
        return
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                yield node


def _source_files() -> list[Path]:
    """The package modules that are not exempt."""
    return [
        py
        for py in repo_files(MLFRAME_DIR)
        if py.name not in _EXEMPT_FILES and not any(frag in py.parts for frag in _EXEMPT_PATH_FRAGMENTS) and not py.name.endswith(".py.old")
    ]


def _missing_in_file(py: Path) -> list[str]:
    """``relpath::name`` for each public top-level symbol of ``py`` that is missing its docstring."""
    rel = py.relative_to(MLFRAME_DIR).as_posix()
    return [f"{rel}::{node.name}" for node in _public_top_level_nodes(py) if not _has_docstring(node)]


_SCAN = pass_scan(_source_files, _missing_in_file)


def _build_missing_set() -> set[str]:
    """``{relpath::name}`` for every public top-level function/class missing a docstring."""
    return {key for keys in _SCAN.results().values() for key in keys}


def test_docstring_detector_catches_a_bare_def_and_passes_a_documented_one():
    """A def with no leading string literal is undocumented; one with a docstring, and a class with one, are documented."""
    bare, documented, klass = ast.parse('def f():\n    return 1\n\n\ndef g():\n    """d"""\n\n\nclass C:\n    """d"""\n').body
    assert not _has_docstring(bare)
    assert _has_docstring(documented)
    assert _has_docstring(klass)


def test_no_new_undocumented_public_symbols():
    """No new undocumented public top-level function/class beyond the frozen baseline."""
    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_text(
            orjson.dumps(sorted(_build_missing_set()), option=orjson.OPT_INDENT_2).decode("utf-8"),
            encoding="utf-8",
        )
        pytest.skip(f"docstring baseline refreshed at {_BASELINE_PATH.name}")
    current = _build_missing_set()

    baseline = set(orjson.loads(_BASELINE_PATH.read_bytes()))
    new = sorted(current - baseline)
    fixed = sorted(baseline - current)

    if fixed:
        sys.stderr.write(
            f"\n[test_no_new_undocumented_public_symbols] "
            f"{len(fixed)} symbol(s) DRAINED — they now have docstrings:\n  "
            + "\n  ".join(fixed[:15])
            + (f"\n  ... and {len(fixed) - 15} more" if len(fixed) > 15 else "")
            + "\n  Refresh baseline to lock in: pytest "
            "tests/test_meta/test_public_docstrings.py "
            "--refresh-docstring-baseline\n"
        )

    if new:
        pytest.fail(
            f"{len(new)} new public symbol(s) WITHOUT a docstring — every "
            f"public def/class should have at least a one-line description. "
            f"Add a docstring, or refresh the baseline if intentional:\n  "
            + "\n  ".join(new[:30])
            + (f"\n  ... and {len(new) - 30} more" if len(new) > 30 else "")
        )
