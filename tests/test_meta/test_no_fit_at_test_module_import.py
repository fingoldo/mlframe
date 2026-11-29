"""No test module trains a model while it is being imported.

Every shard imports every test module to collect it, so a fit at import time is paid by all shards before the first test, outside any
test timeout. One full fit there kept the macOS shards in collection until the job cap cancelled them, three hours with nothing run.
A one-off setup belongs in a fixture, which runs only when a test that needs it is selected.
"""

from __future__ import annotations
from tests.test_meta._scan_guard import assert_scanned_enough
from tests.test_meta._shared_ast_cache import parsed_ast

import ast
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parents[1]
TRAINING_CALLS = {"fit", "fit_transform", "fit_predict", "train_mlframe_models_suite"}


def _call_name(node: ast.Call) -> str:
    """Name of the called function or method, or an empty string for any other callee."""
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _trains(nodes: list) -> bool:
    """True when any statement in ``nodes`` calls a training entry point, looking through nested blocks but not into nested definitions."""
    for node in nodes:
        stack = [node]
        while stack:
            current = stack.pop()
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(current, ast.Call) and _call_name(current) in TRAINING_CALLS:
                return True
            stack.extend(ast.iter_child_nodes(current))
    return False


def _is_main_guard(node: ast.stmt) -> bool:
    """True for ``if __name__ == "__main__":``, whose body does not run when the module is imported."""
    return isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"


def _calls_outside_lambdas(node: ast.AST):
    """Every call under ``node`` that runs when the node does: a lambda body is not run until the lambda is called."""
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, ast.Lambda):
            continue
        if isinstance(current, ast.Call):
            yield current
        stack.extend(ast.iter_child_nodes(current))


def _import_time_fits(tree: ast.Module) -> list:
    """Lines of the module-level statements that train, directly or through a function defined in the same module."""
    module_level = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not _is_main_guard(n)]
    calls = {id(n): [c for c in _calls_outside_lambdas(n) if isinstance(c.func, ast.Name)] for n in module_level}
    # only a function that a module-level statement calls by name can make that statement train: the bodies of the other functions (most of a test module) need no walk
    called = {c.func.id for node_calls in calls.values() for c in node_calls if isinstance(c.func, ast.Name)}
    training_functions = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in called and _trains(n.body)}
    lines = []
    for node in module_level:
        if _trains([node]) or any(isinstance(c.func, ast.Name) and c.func.id in training_functions for c in calls[id(node)]):
            lines.append(node.lineno)
    return lines


def test_import_time_scan_sees_a_fit_run_through_a_module_function():
    """The scan reports a module-level call to a helper that fits, which is the shape that stalled collection."""
    source = "def warm():\n    model.fit(x, y)\n\nwarm()\n"
    assert _import_time_fits(ast.parse(source)) == [4]
    assert _import_time_fits(ast.parse("def warm():\n    model.fit(x, y)\n")) == []
    assert _import_time_fits(ast.parse("model.fit(x, y)\n")) == [1]
    assert _import_time_fits(ast.parse("if __name__ == '__main__':\n    model.fit(x, y)\n")) == []
    assert _import_time_fits(ast.parse("def f():\n    m.fit(x)\nS = {'a': lambda: f()}\n")) == []
    assert _import_time_fits(ast.parse("def other():\n    model.fit(x, y)\n\ndef quiet():\n    return 1\n\nwith ctx():\n    quiet()\n")) == []
    assert _import_time_fits(ast.parse("with ctx():\n    warm()\n\ndef warm():\n    model.fit(x, y)\n")) == [1]


def test_no_test_module_trains_a_model_at_import():
    """Collecting the suite runs no fit: no module-level statement of any test file trains."""
    offenders = []
    files = sorted(p for pattern in ("test_*.py", "conftest.py") for p in TESTS_ROOT.rglob(pattern))
    assert_scanned_enough(len(files), "tests")
    for path in files:
        tree = parsed_ast(path)  # the process-wide parse cache: None for a file that does not decode or parse, which this scan skips as before
        if tree is None:
            continue
        for line in _import_time_fits(tree):
            offenders.append(f"{path.relative_to(TESTS_ROOT).as_posix()}:{line}")
    assert not offenders, "test modules that train at import time (move the call into a fixture):\n  " + "\n  ".join(offenders)
