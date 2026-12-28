"""Every advising message in composite/ is registered with the test that follows it (py_ci_shared.printed_advice)."""

from __future__ import annotations

import ast
from pathlib import Path


import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check
from py_ci_shared._core.source import parse_file

from tests.test_meta._gates_pass import gates
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

REPO_ROOT = Path(__file__).resolve().parents[2]
_ADVICE_TESTS = REPO_ROOT / "tests" / "training" / "composite" / "test_printed_advice.py"


def _advice_table(tree: ast.Module) -> dict[str, str]:
    """``PRINTED_ADVICE_TESTS`` of that module, whose keys are ``_C + "<path>::<function>#<n>"``. The module is not imported: it trains models."""
    values = {node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    prefix, table = ast.literal_eval(values["_C"]), values["PRINTED_ADVICE_TESTS"]
    assert isinstance(table, ast.Dict)
    found = {}
    for key, value in zip(table.keys, table.values):
        assert isinstance(key, ast.BinOp) and isinstance(key.left, ast.Name) and key.left.id == "_C", "a key of PRINTED_ADVICE_TESTS is not `_C + '...'`"
        found[prefix + ast.literal_eval(key.right)] = ast.literal_eval(value)
    return found


def _printed_advice_check():
    """The per-file form of :func:`_scan_printed_advice`."""
    from py_ci_shared import printed_advice

    root = REPO_ROOT / "src" / "mlframe" / "training" / "composite"
    files = [path for path in repo_files(root) if "_benchmarks" not in path.parts]
    return printed_advice.find_printed_advice.per_file(files, REPO_ROOT)


@checked_per_file(_printed_advice_check)
def _scan_printed_advice():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_printed_advice_check())


_printed_advice = gates.add(_scan_printed_advice)


def test_every_composite_advice_has_a_test_that_follows_it():
    """A new message that tells the reader to act needs an entry in PRINTED_ADVICE_TESTS and the test it names; a removed one its entry gone."""
    found = {a.key: a for a in _printed_advice()}
    tree = parse_file(_ADVICE_TESTS)  # one-parse-ok: one test module
    table = _advice_table(tree)
    tests = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert len(found) >= 15, "the scan lost its subject"
    unregistered = sorted(repr(found[k]) for k in set(found) - set(table))
    assert not unregistered, "add a test that follows each advice to PRINTED_ADVICE_TESTS: " + "; ".join(unregistered)
    assert not sorted(set(table) - set(found)), f"stale PRINTED_ADVICE_TESTS keys: {sorted(set(table) - set(found))}"
    missing = sorted(set(table.values()) - tests)
    assert not missing, f"PRINTED_ADVICE_TESTS names tests that do not exist: {missing}"
