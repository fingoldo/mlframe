"""A test module that trains the full suite from three or more tests shares one training through a fixture.

``train_mlframe_models_suite`` is the most expensive call a test can make. test_composite_integration.py ran it from eight test functions, six of them on the
same frame with nearly the same config, each to inspect one metadata slot - ten minutes for assertions that needed one run. A module-scoped fixture that trains
once and lets each test assert against the result did the same job in 45 seconds. Modules where three or more test functions call the suite directly are
recorded in ``_heavy_training_baseline.json`` with their count, which may only shrink.
"""

from __future__ import annotations

from py_ci_shared._core import nodes_of, walk
from tests.test_meta._scan_guard import assert_scanned_enough

import ast
import orjson
from pathlib import Path
import pytest
from tests.test_meta._gates_pass import pass_scan, text_of, tree_of
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it


_TESTS_DIR = Path(__file__).resolve().parents[1]
_BASELINE = Path(__file__).resolve().parent / "_heavy_training_baseline.json"
_SUITE_CALLS = frozenset({"train_mlframe_models_suite"})
_THRESHOLD = 3


def _is_raises_block(node: ast.AST) -> bool:
    """True for ``with pytest.raises(...)``: the suite call inside it fails in input validation, before any model is fit."""
    return isinstance(node, ast.With) and any(
        isinstance(item.context_expr, ast.Call) and getattr(item.context_expr.func, "attr", getattr(item.context_expr.func, "id", None)) == "raises"
        for item in node.items
    )


def _is_trainer_call(node: ast.AST) -> bool:
    """True for a call to the suite trainer, by name or attribute."""
    return isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) in _SUITE_CALLS


def direct_suite_trainings(tree: ast.Module) -> list[str]:
    """Names of the test functions that train through the suite themselves (a fixture that does it is the fix, not a finding).

    A suite call inside ``pytest.raises`` is an error-path probe that never reaches training, so it is not counted.
    """
    out = []
    for func in (n for n in nodes_of(tree, ast.FunctionDef, ast.AsyncFunctionDef) if n.name.startswith("test_")):
        nodes = list(walk(func))
        probes = {id(c) for w in nodes if _is_raises_block(w) for c in walk(w)}
        if any(_is_trainer_call(c) and id(c) not in probes for c in nodes):
            out.append(func.name)
    return out


def _files() -> list:
    """The files this check reads."""
    files = repo_files(_TESTS_DIR, "test_*.py")
    assert_scanned_enough(len(files), str(_TESTS_DIR), minimum=20)
    return [path for path in files if "__pycache__" not in path.parts]


def _trainings_in_file(path) -> int:
    # A call to the trainer needs its name in the file's text: most test files never mention it, and are not parsed or walked.
    """What one file contributes to this check."""
    text = text_of(path)
    if text is None or not any(name in text for name in _SUITE_CALLS):
        return 0
    tree = tree_of(path)
    return 0 if tree is None else len(direct_suite_trainings(tree))


_SCAN = pass_scan(_files, _trainings_in_file)


def _scan() -> dict[str, int]:
    """``{module: n direct suite trainings}`` for every test module at or over the threshold."""
    return {path.relative_to(_TESTS_DIR).as_posix(): n for path, n in sorted(_SCAN.results().items()) if n >= _THRESHOLD}


def test_heavy_trainings_are_shared_through_a_fixture():
    """No module gains direct suite trainings beyond its recorded count; a module that drains must lower its record."""
    got = _scan()
    recorded = orjson.loads(_BASELINE.read_bytes())
    grew = {m: (recorded.get(m, 0), n) for m, n in got.items() if n > recorded.get(m, 0)}
    shrank = {m: (n, got.get(m, 0)) for m, n in recorded.items() if got.get(m, 0) < n}
    assert not grew, ("these modules train the full suite from more test functions than recorded; train once in a module-scoped "
                      f"fixture and assert against it (recorded, now): {grew}")
    assert not shrank, f"these modules train less often now; lower their record in {_BASELINE.name} (recorded, now): {shrank}"


def test_the_scan_counts_direct_calls_and_not_the_fixture():
    """Canary: three test functions calling the suite are counted; a fixture that calls it is not."""
    src = (
        "import pytest\n"
        "@pytest.fixture(scope='module')\n"
        "def run():\n"
        "    return train_mlframe_models_suite(df=1)\n"
        "def test_a():\n"
        "    train_mlframe_models_suite(df=1)\n"
        "def test_b(run):\n"
        "    assert run\n"
        "def test_c():\n"
        "    core.train_mlframe_models_suite(df=2)\n"
    )
    assert direct_suite_trainings(ast.parse(src)) == ["test_a", "test_c"]  # one-parse-ok: a synthetic snippet, not the corpus


def test_the_scan_ignores_suite_calls_inside_pytest_raises():
    """Canary: an input-validation probe (the suite call inside ``pytest.raises``) never trains, so it is not counted; a real training is."""
    src = (
        "import pytest\n"
        "def test_probe_only():\n"
        "    with pytest.raises(TypeError):\n"
        "        train_mlframe_models_suite([[1]], 'y', 'm')\n"
        "def test_real_training():\n"
        "    train_mlframe_models_suite(df=1)\n"
    )
    assert direct_suite_trainings(ast.parse(src)) == ["test_real_training"]  # one-parse-ok: a synthetic snippet, not the corpus
