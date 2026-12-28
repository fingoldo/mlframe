"""Registry-transform ``fit`` / ``forward`` / ``inverse`` calls go through ``call_transform``, which forwards what the transform takes.

A bare ``transform.fit(y, base)`` drops ``groups`` and ``sample_weight`` silently: a grouped transform refit without its groups raised mid-discovery, per-fold
refits fell back to global parameters, and chain fits ignored the weights. ``call_transform`` passes each optional argument exactly when the transform declares
it and fails loudly when a required one is missing. Every call in composite/ and core/ goes through it; there is no baseline of exceptions.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest
from py_ci_shared._core import nodes_of, walk
from tests.test_meta._repo_files import PACKAGE_DIR, repo_files
from tests.test_meta._gates_pass import pass_scan, tree_of

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it


_PKG = PACKAGE_DIR
_SCOPE = (_PKG / "training" / "composite", _PKG / "training" / "core")
_OPS = frozenset({"fit", "forward", "inverse"})
_TRANSFORM_NAMES = frozenset({"transform", "tr", "_t", "_transform", "bivariate", "unary", "tf", "chain_tf", "_tf"})
_SOURCES = frozenset({"get_transform", "TRANSFORMS_REGISTRY", "_TRANSFORMS_REGISTRY"})


def _bound_transforms(func: ast.AST) -> set[str]:
    """Local names bound from ``get_transform(...)`` or a registry subscript inside ``func``."""
    out = set()
    for node in walk(func):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = node.value
            src = v.func if isinstance(v, ast.Call) else (v.value if isinstance(v, ast.Subscript) else None)
            name = getattr(src, "id", getattr(src, "attr", None))
            if name in _SOURCES:
                out.add(node.targets[0].id)
    return out


def bare_calls(tree: ast.Module) -> list[tuple[str, str, int]]:
    """``(function, op, line)`` for every bare ``<transform>.fit/forward/inverse(...)`` call."""
    out = []
    for func in (n for n in nodes_of(tree, ast.FunctionDef, ast.AsyncFunctionDef)):
        names = _TRANSFORM_NAMES | _bound_transforms(func)
        for node in walk(func):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _OPS
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in names):
                out.append((func.name, node.func.attr, node.lineno))
    return sorted(set(out), key=lambda t: t[2])


def _files() -> list:
    """The composite and core modules that must use the gateway."""
    return [path for root in _SCOPE for path in repo_files(root) if "_benchmarks" not in path.parts and path.name != "_call_gateway.py"]


def _calls_in_file(path: Path) -> list[tuple[str, str, int]] | None:
    """The bare calls of one module, or None when it does not parse."""
    tree = tree_of(path)
    return None if tree is None else bare_calls(tree)


_SCAN = pass_scan(_files, _calls_in_file)


def _scan() -> Counter:
    """``path::function::op`` counts over composite and core."""
    counts: Counter = Counter()
    scanned = 0
    for path, found in _SCAN.results().items():
        if found is None:
            continue
        scanned += 1
        rel = path.relative_to(_PKG).as_posix()
        for func, op, _line in found:
            counts[f"{rel}::{func}::{op}"] += 1
    assert scanned >= 250, f"scanned only {scanned} modules; the scope no longer matches the tree"
    return counts


def test_no_bare_transform_calls():
    """No bare call remains; the 53 recorded when the gateway was introduced are all routed through it."""
    got = _scan()
    assert not got, f"route these transform calls through call_transform(transform, op, ..., groups=..., sample_weight=...): {dict(got)}"


def test_the_scan_sees_a_bare_call_and_not_the_gateway():
    """Canary: a bare fit on a ``get_transform`` result is flagged; the gateway call is not."""
    src = '''
def f(name, y, base, groups):
    t = get_transform(name)
    p = t.fit(y, base)
    q = call_transform(t, "fit", y, base, groups=groups)
    return t.inverse(y, base, p)
'''
    assert [(fn, op) for fn, op, _ in bare_calls(ast.parse(src))] == [("f", "fit"), ("f", "inverse")]  # one-parse-ok: a synthetic snippet, not the corpus
