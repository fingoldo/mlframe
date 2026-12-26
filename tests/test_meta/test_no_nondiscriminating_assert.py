"""Meta-test: a test function must be able to FAIL.

This institutionalises the scan that produced the 2026-09-01 audit's `xcut_nondiscriminating_asserts` cluster -- 27 findings from 24,528 test functions -- so
the shapes it found cannot reappear unnoticed. Every one of them was a test that passed for a reason unrelated to the property it claimed to check, and several
were provably incapable of failing at all:

* **Zero assertions.** A negative contract ("bf16 must NOT be auto-set on CPU") whose whole body is a `fit()` call, closing with "if we got here without
  crashing, the plumbing worked" -- false, because the library it tests accepts the wrong value with a warning rather than an error.
* **Every assertion swallowed.** A Hypothesis property test wrapping all four of its assertions in
  `except AssertionError: pass`, so across 50 generated examples none could fail the suite.
* **Every assertion behind an `if`.** Five prediction-sanity tests guarded by `hasattr` + not-None + non-empty, so a suite that stopped producing predictions --
  the regression they are the last line of defence against -- passed all five by satisfying none of the guards. And a late-binding regression test whose one
  assertion sat behind `if result is not None`, which is how it passed despite checking for two attributes the result type does not have.
* **An `if` whose body is `pass`.** The comparison named in a test's own title, written as a no-op; a documented expectation ("default_beta must NOT trigger at
  n=2000") written as a no-op directly beneath the comment saying it would be wrong.
* **An imperative `pytest.xfail(...)`** as the last statement, discarding the measurement just taken -- one of
  which was concealing a gap that had already CLOSED.

Detector, per test function, flagging when ANY holds:
  1. no `assert` and no `pytest.raises` / `pytest.warns` / `pytest.approx` / `assert*` helper call anywhere;
  2. an `except` handler that catches `AssertionError` (or bare/`Exception`) with a body that does not re-raise;
  3. at least one assertion and EVERY assertion nested inside an `if`;
  4. an `if` statement whose body is exactly `pass`;
  5. an imperative `pytest.xfail(...)` call;
  6. a `test_biz_val_*` function whose asserts are all isinstance / None / non-empty checks, with no numeric comparison
     (a business-value test that cannot tell a better model from a worse one);
  7. the shared assertion shapes of `py_ci_shared.nondiscriminating_shapes`: literal ranges spanning 20x or more, min/max
     envelopes, a median error in a round-trip test, and a `pytest.skip` the data decides.

Fixture-only helpers, `conftest.py` and parametrised-skip scaffolding are excluded by the `test_*` name gate.

Kept as a local scanner even though the same logic now ships centrally as `pyutilz.dev.code_audit.scan_nondiscriminating_test_functions`: the shared ratchet in
`test_code_audit_baseline.py` is rooted at the mlframe PACKAGE directory, so it cannot see `tests/` at all -- and `tests/` is the only place this check has
anything to say. The two sibling classes distilled from the same audit (additive-epsilon denominators, non-neutral except fallbacks) apply to the package and
ARE covered by that shared ratchet, so their local copies were retired rather than maintained twice. Baseline-diffed -- 24k functions cannot be fixed at once,
and the value is in stopping NEW ones. Refresh with ``--refresh-nondiscriminating-assert-baseline`` after reviewing a finding.

Entries are keyed on ``file:function:reasons``, deliberately WITHOUT the line number. Keying on the line makes every entry below an edit look new the moment
anything above it grows or shrinks, so a one-line change in a 4000-line test file reports dozens of untouched functions as fresh violations -- the report is
then noise and the honest response to it is to refresh the baseline without reading, which is exactly the habit this file exists to prevent. The line number is
still reported, it just does not form the identity.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import orjson
import pytest
from py_ci_shared.nondiscriminating_shapes import SHAPE_HELP, shape_reasons

from tests.test_meta import _memory_governor as governor
from tests.test_meta._shared_ast_cache import walk_statements
from tests.test_meta._one_pass import in_pass
from tests.test_meta._gates_pass import pass_scan, text_of, tree_of

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]

_TESTS_DIR = Path(__file__).resolve().parent.parent
_BASELINE_PATH = Path(__file__).resolve().parent / "_nondiscriminating_assert_baseline.json"

_FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
# Calls that carry a real check even though they are not `assert` statements.
_ASSERTING_CALLS = frozenset({"raises", "warns", "approx", "fail", "assert_array_equal", "assert_allclose", "assert_frame_equal", "assert_series_equal"})


def _refresh_requested() -> bool:
    """True if ``--refresh-nondiscriminating-assert-baseline`` was passed on the pytest command line."""
    return "--refresh-nondiscriminating-assert-baseline" in sys.argv


# An entry keeps its function (and so its module's tree) alive, hence the charge per node rather than per pointer.
_KEEP_BYTES_PER_NODE = 280
_OWN_NODES: dict[int, tuple[ast.AST, list[ast.AST]]] = {}


def _own_nodes(func: ast.AST) -> list[ast.AST]:
    """Nodes of ``func`` without descending into nested function definitions (a helper's asserts are its own); computed once per function."""
    hit = _OWN_NODES.get(id(func))
    if hit is not None and hit[0] is func:
        return hit[1]
    nodes: list[ast.AST] = []
    # A function's BODY only: its decorator list would turn the declarative `@pytest.mark.xfail(...)` into an imperative-xfail finding.
    stack = list(func.body) if isinstance(func, _FUNC_NODES) else list(ast.iter_child_nodes(func))
    while stack:
        node = stack.pop()
        nodes.append(node)
        if not isinstance(node, _FUNC_NODES):
            stack.extend(ast.iter_child_nodes(node))
    if in_pass() or governor.may_keep(_KEEP_BYTES_PER_NODE * len(nodes)):  # in the pass it is cleared with its file, so not charged
        _OWN_NODES[id(func)] = (func, nodes)
    return nodes


_STATEMENT_KINDS = (ast.stmt, ast.excepthandler, ast.match_case)
_OWN_STATEMENTS: dict[int, tuple[ast.AST, list[ast.AST]]] = {}
governor.register(_OWN_NODES.clear)
governor.register(_OWN_STATEMENTS.clear)


def _own_statements(func: ast.AST) -> list[ast.AST]:
    """The statements and except handlers of ``func`` without descending into nested function definitions; computed once per function.

    The checks that look for ``assert``, ``if``, ``del`` and handler nodes read these instead of every expression node of the function.
    """
    hit = _OWN_STATEMENTS.get(id(func))
    if hit is not None and hit[0] is func:
        return hit[1]
    nodes: list[ast.AST] = []
    stack = list(func.body) if isinstance(func, _FUNC_NODES) else [c for c in ast.iter_child_nodes(func) if isinstance(c, _STATEMENT_KINDS)]
    while stack:
        node = stack.pop()
        nodes.append(node)
        if not isinstance(node, _FUNC_NODES):
            stack.extend(c for c in ast.iter_child_nodes(node) if isinstance(c, _STATEMENT_KINDS))
    if in_pass() or governor.may_keep(_KEEP_BYTES_PER_NODE * len(nodes)):
        _OWN_STATEMENTS[id(func)] = (func, nodes)
    return nodes


def _has_any_check(func: ast.AST, handles: frozenset = frozenset()) -> bool:
    """True when the function contains an assert statement or a call that performs a check."""
    if any(isinstance(node, ast.Assert) for node in _own_statements(func)):
        return True  # the common case, found without building the function's full node list
    for node in _own_nodes(func):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            # lstrip("_") so a PRIVATE assertion helper counts: a suite naming its shared checker _assert_traceback_preserved is doing the refactor this check should
            # encourage, and matching only the public spelling reported a whole file of delegating tests as no-assert.
            if name in _ASSERTING_CALLS or name.lstrip("_").startswith("assert") or (isinstance(fn, ast.Name) and name in handles):
                return True
    return False


def _swallows_assertion_error(func: ast.AST) -> bool:
    """True when a handler catches AssertionError (directly or via Exception/bare) and does not re-raise."""
    for node in _own_statements(func):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is None:
            caught = {"BaseException"}
        else:
            caught = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
        if not (caught & {"AssertionError", "Exception", "BaseException"}):
            continue
        if any(isinstance(inner, ast.Raise) for inner in ast.walk(node)):
            continue
        # A handler containing its own assertion is checking the failure, not swallowing it.
        if any(isinstance(inner, ast.Assert) for inner in ast.walk(node)):
            continue
        return True
    return False


def _every_assert_is_conditional(func: ast.AST) -> bool:
    """True when the function has assertions and every one of them is nested inside an `if`."""
    asserts = [n for n in _own_statements(func) if isinstance(n, ast.Assert)]
    if not asserts:
        return False
    conditional: set = set()
    for node in _own_statements(func):
        if isinstance(node, ast.If):
            conditional.update(id(inner) for inner in ast.walk(node) if isinstance(inner, ast.Assert))
    return all(id(a) in conditional for a in asserts)


def _has_pass_only_if(func: ast.AST) -> bool:
    """True when an `if` body is exactly `pass` -- a documented expectation written as a no-op."""
    for node in _own_statements(func):
        if isinstance(node, ast.If) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            return True
    return False


def _has_imperative_xfail(func: ast.AST) -> bool:
    """True when the body calls ``pytest.xfail(...)``, which discards whatever was measured."""
    for node in _own_nodes(func):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "xfail":
            return True
    return False


def _is_emptiness_check(node: ast.Compare) -> bool:
    """``len(x) > 0`` / ``len(x) >= 1``: an ordering comparison that says nothing about a value."""
    left, right = node.left, node.comparators[0]
    is_len = isinstance(left, ast.Call) and getattr(left.func, "id", None) == "len"
    return is_len and len(node.ops) == 1 and isinstance(right, ast.Constant) and right.value in (0, 1)


def _is_trivial_assertion(test: ast.AST) -> bool:
    """An assertion that holds for a worse model as well as a better one: type, None, non-empty or bare truthiness checks."""
    if isinstance(test, ast.BoolOp):
        return all(_is_trivial_assertion(v) for v in test.values)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_trivial_assertion(test.operand)
    if isinstance(test, ast.Call):
        return getattr(test.func, "id", None) in {"isinstance", "hasattr", "callable"}
    if isinstance(test, ast.Compare):
        return all(isinstance(op, (ast.Is, ast.IsNot)) for op in test.ops) or _is_emptiness_check(test)
    return isinstance(test, (ast.Name, ast.Attribute))


def _biz_val_without_numeric_check(func: ast.AST) -> bool:
    """A ``test_biz_val_*`` function whose every assertion is trivial and that calls no checking helper."""
    if not func.name.startswith("test_biz_val_"):
        return False
    asserts = [n for n in _own_nodes(func) if isinstance(n, ast.Assert)]
    helpers = any(
        isinstance(n, ast.Call) and (getattr(n.func, "attr", getattr(n.func, "id", "")) or "").lstrip("_").startswith(("assert", "raises", "warns", "approx"))
        for n in _own_nodes(func)
    )
    return bool(asserts) and not helpers and all(_is_trivial_assertion(a.test) for a in asserts)


_LATER_SHAPE_HELP = {
    **SHAPE_HELP,
    "biz-val-no-numeric": "a business-value test must compare a number: isinstance / None / non-empty checks pass for a worse model too",
}


def _reasons(func: ast.AST, xfail_possible: bool = True, handles: frozenset = frozenset()) -> list:
    """Every nondiscriminating shape this function exhibits, as short slugs; ``xfail_possible`` is False for a module whose text never says ``xfail``."""
    out: list = []
    if not _has_any_check(func, handles):
        out.append("no-assert")
    if _swallows_assertion_error(func):
        out.append("swallows-assertionerror")
    if _every_assert_is_conditional(func):
        out.append("all-asserts-conditional")
    if _has_pass_only_if(func):
        out.append("pass-body-if")
    if xfail_possible and _has_imperative_xfail(func):
        out.append("imperative-xfail")
    return out


def _candidate_files() -> list[Path]:
    """The files this gate scans; the population canary asserts the list is not empty."""
    return sorted(_TESTS_DIR.rglob("test_*.py"))


def _files() -> list:
    """The files this check reads."""
    return [py for py in _candidate_files() if "__pycache__" not in py.parts]


def _gate_handles(tree: ast.Module) -> frozenset:
    """Module-level names bound to ``gates.add(...)``: calling one runs the registered gate, which raises on a finding."""
    return frozenset(
        target.id
        for stmt in tree.body
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) == "gates.add"
        for target in stmt.targets
        if isinstance(target, ast.Name)
    )


def _offences_in_file(py) -> set[str]:
    """What one file contributes to this check."""
    out: set = set()
    tree = tree_of(py)
    if tree is None:
        return out
    rel = py.relative_to(_TESTS_DIR).as_posix()
    xfail_possible = "xfail" in (text_of(py) or "")  # a ``.xfail(...)`` call names xfail in the module text
    handles = _gate_handles(tree)
    for func in walk_statements(tree):
        if not isinstance(func, _FUNC_NODES) or not func.name.startswith("test_"):
            continue
        reasons = _reasons(func, xfail_possible, handles)
        if reasons:
            out.add(f"{rel}:{func.name}:{','.join(reasons)}")
        # The later shapes get one key each, so adding a shape never re-keys the entries recorded before it.
        extra = shape_reasons(func) + (["biz-val-no-numeric"] if _biz_val_without_numeric_check(func) else [])
        out.update(f"{rel}:{func.name}:{r}" for r in extra)
    _OWN_NODES.clear()  # they hold the function nodes, and through them this file's tree
    _OWN_STATEMENTS.clear()
    return out


_SCAN = pass_scan(_files, _offences_in_file)


def _build_offending_set() -> set:
    """``{"relpath:func:reasons", ...}`` for every nondiscriminating test function under ``tests/``."""
    out: set = set()
    for found in _SCAN.results().values():
        out |= found
    return out


_CANARY_SOURCE = """
def test_no_check():
    fit()

def test_swallows():
    try:
        assert f()
    except AssertionError:
        pass

def test_conditional(x):
    if x:
        assert x

def test_pass_if(x):
    if x:
        pass
    assert x

def test_xfails():
    assert f()
    pytest.xfail("later")

def test_late_skip():
    x = compute()
    if x:
        pytest.skip("the data decided")
    assert x

def test_discriminates():
    assert f() == 3

@pytest.mark.xfail(strict=True, reason="known gap")
def test_declaratively_marked():
    assert f() == 3
"""


def test_scanner_flags_each_nondiscriminating_shape_and_passes_a_discriminating_test():
    """Every shape the scanner names is reported for its canary function and the clean one gets no reason at all."""
    funcs = {n.name: n for n in ast.walk(ast.parse(_CANARY_SOURCE)) if isinstance(n, ast.FunctionDef)}  # one-parse-ok: a synthetic snippet, not the corpus
    assert len(funcs) == 8
    assert _reasons(funcs["test_no_check"]) == ["no-assert"]
    assert _reasons(funcs["test_swallows"]) == ["swallows-assertionerror"]
    assert _reasons(funcs["test_conditional"]) == ["all-asserts-conditional"]
    assert _reasons(funcs["test_pass_if"]) == ["pass-body-if"]
    assert _reasons(funcs["test_xfails"]) == ["imperative-xfail"]
    assert shape_reasons(funcs["test_late_skip"]) == ["late-skip"]
    assert _reasons(funcs["test_discriminates"]) == []
    assert _reasons(funcs["test_declaratively_marked"]) == []  # the marker is a decorator, not an imperative xfail in the body
    assert shape_reasons(funcs["test_discriminates"]) == []


def test_no_new_nondiscriminating_assert():
    """No test function is added that cannot fail for the reason it claims to check."""
    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_bytes(orjson.dumps(sorted(_build_offending_set()), option=orjson.OPT_INDENT_2))  # bytes: text mode on Windows writes CRLF
        pytest.skip("nondiscriminating-assert baseline written")
    current = _build_offending_set()

    baseline = set(orjson.loads(_BASELINE_PATH.read_bytes()))
    added = sorted(current - baseline)
    assert not added, (
        "New test function(s) that cannot fail for the reason they claim to check:\n  "
        + "\n  ".join(added)
        + "\n\n  no-assert                 the body runs code and checks nothing; 'it did not crash' is not the\n"
        "                            contract, and a library that accepts a wrong value with a warning makes\n"
        "                            that reasoning false outright.\n"
        "  swallows-assertionerror   `except AssertionError: pass` (or a broad except with no re-raise) means no\n"
        "                            assertion inside can ever fail the suite.\n"
        "  all-asserts-conditional   every assertion sits behind an `if`, so the STRONGER failure -- the object\n"
        "                            not being produced at all -- skips the check instead of failing it. Assert\n"
        "                            the precondition too.\n"
        "  pass-body-if              a documented expectation written as a no-op; if the comment says a state is\n"
        "                            wrong, assert that it does not occur.\n"
        "  imperative-xfail          `pytest.xfail(...)` discards the measurement just taken. Measure first and\n"
        "                            xfail only when the gap is confirmed still open, so a gap that CLOSES is\n"
        "                            reported rather than concealed.\n\n"
        + "".join(f"  {slug:<25} {why}\n" for slug, why in _LATER_SHAPE_HELP.items())
        + "\nIf a flag is a genuine false positive, refresh with --refresh-nondiscriminating-assert-baseline."
    )


def test_a_call_of_a_gate_handle_counts_as_a_check():
    """A test whose body calls a ``gates.add`` handle is checking; a call of any other module name is not."""
    tree = ast.parse("_gate = gates.add(assert_x)\n_other = build()\n\ndef test_a():\n    _gate()\n\ndef test_b():\n    _other()\n")  # one-parse-ok: a synthetic snippet
    handles = _gate_handles(tree)
    checked = {node.name: "no-assert" not in _reasons(node, False, handles) for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert checked == {"test_a": True, "test_b": False}
