"""An MRMR instance built without ``__init__`` must run the optimizer ``MRMR()`` runs (audit 2026-11-20, D_api_tests_perf F04).

The readers of ``fe_optimizer`` take ``getattr(self, "fe_optimizer", <fallback>)``; a fallback that differs from the constructor default silently runs
another optimizer on an instance created through ``object.__new__`` or a subclass that bypasses the constructor.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from py_ci_shared._core import walk

from tests.test_meta._scan_guard import assert_scanned_enough
from tests.test_meta._declared import mrmr_default
from tests.test_meta._gates_pass import pass_scan, text_of, tree_of
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe" / "feature_selection"
_ATTRIBUTE = "fe_optimizer"


def _files() -> list[Path]:
    """The feature-selection modules, benchmarks excluded."""
    files = [path for path in repo_files(_SRC) if "_benchmarks" not in path.parts]
    assert_scanned_enough(len(files), "src/mlframe/feature_selection")
    return files


def _fallbacks_in(path: Path) -> "list[tuple[str, int, object]]":
    """``(file, line, fallback)`` of every ``getattr(self, "fe_optimizer", <literal>)`` in one file."""
    if _ATTRIBUTE not in text_of(path):
        return []  # the fallback being hunted names the attribute as a string literal
    found: list[tuple[str, int, object]] = []
    for node in walk(tree_of(path)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) == 3):
            continue
        obj, name, fallback = node.args
        if isinstance(obj, ast.Name) and obj.id == "self" and isinstance(name, ast.Constant) and name.value == _ATTRIBUTE and isinstance(fallback, ast.Constant):
            found.append((path.relative_to(_SRC).as_posix(), node.lineno, fallback.value))
    return found


_SCAN = pass_scan(_files, _fallbacks_in)


def test_fe_optimizer_fallback_equals_the_constructor_default():
    """Every literal fallback of ``fe_optimizer`` in the feature-selection package equals the default of ``MRMR.__init__``."""
    default = mrmr_default(_ATTRIBUTE)
    fallbacks = [item for found in _SCAN.results().values() for item in found]
    assert fallbacks, "no getattr(self, 'fe_optimizer', ...) reader found: the scan no longer matches the code, or the readers moved"
    wrong = [(file, line, value) for file, line, value in fallbacks if value != default]
    assert not wrong, f"fallbacks that differ from the constructor default {default!r}: {wrong}"
