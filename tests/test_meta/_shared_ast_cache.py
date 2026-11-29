"""Process-wide cache for ``path -> parsed AST``, shared across every meta-test that
independently walks ``src/mlframe/**/*.py``.

Each scanner keeps its OWN directory walk and skip logic (they differ: some skip
``_benchmarks/``, some skip ``legacy/``, etc.) -- only the ``read_text()`` +
``ast.parse()`` pair is shared. Under pytest-xdist, ``@cache`` is process-scoped
(one cache per worker), so a file visited by several scanner tests that happen to
land on the same worker is read and parsed once instead of once per scanner.
"""

from __future__ import annotations

import ast
import gc
from functools import cache
from pathlib import Path


@cache
def source_text(path: Path) -> str | None:
    """Read ``path`` once; returns None on decode/OS errors."""
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


@cache
def parsed_ast(path: Path) -> ast.Module | None:
    """AST-parse ``path`` once (reusing the cached ``source_text``); returns None on decode/syntax errors."""
    src = source_text(path)
    if src is None:
        return None
    # The collector is paused for the parse: building a tree allocates tens of thousands of nodes, each few-thousand-allocation collection walks all that
    # is already built, and the trees are kept for the whole session. Measured over the repo's 6.7k modules: 13.8 s -> 7.1 s CPU, identical trees.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return ast.parse(src, filename=str(path))
    except SyntaxError:
        return None
    finally:
        if was_enabled:
            gc.enable()


_NODE_LISTS: dict[int, tuple[ast.AST, list[ast.AST]]] = {}


def walk_cached(tree: ast.AST) -> list[ast.AST]:
    """``list(ast.walk(tree))`` computed once per tree object and shared by every scanner that walks the same cached module.

    The tree is stored beside its node list so the ``id`` key can never be reused by a different, later-allocated tree.
    """
    hit = _NODE_LISTS.get(id(tree))
    if hit is None or hit[0] is not tree:
        hit = (tree, list(ast.walk(tree)))
        _NODE_LISTS[id(tree)] = hit
    return hit[1]


_STATEMENT_NODES = (ast.stmt, ast.excepthandler, ast.match_case)
_STATEMENT_LISTS: dict[int, tuple[ast.AST, list[ast.AST]]] = {}


def walk_statements(node: ast.AST) -> list[ast.AST]:
    """``walk(node)`` restricted to statements, except handlers and match cases, in the same breadth-first order, computed once per node.

    A statement can only be the child of another statement, so the walk never enters an expression: the scanners that look for assignments, returns, ``if``
    and ``del`` statements and function definitions see the same nodes in the same order without visiting the (much larger) expression trees.
    The node is stored beside its list so a recycled ``id`` can never return another tree's statements.
    """
    hit = _STATEMENT_LISTS.get(id(node))
    if hit is not None and hit[0] is node:
        return hit[1]
    out: list[ast.AST] = [node]
    index = 0
    while index < len(out):
        for child in ast.iter_child_nodes(out[index]):
            if isinstance(child, _STATEMENT_NODES):
                out.append(child)
        index += 1
    _STATEMENT_LISTS[id(node)] = (node, out)
    return out
