"""Process-wide cache for ``path -> parsed AST``, shared across every meta-test that independently walks ``src/mlframe/**/*.py``.

Each scanner keeps its OWN directory walk and skip logic (they differ: some skip ``_benchmarks/``, some skip ``legacy/``, etc.) -- only the ``read_text()`` +
``ast.parse()`` pair is shared. Under pytest-xdist the cache is process-scoped (one cache per worker), so a file visited by several scanner tests that happen to
land on the same worker is read and parsed once instead of once per scanner.

What is kept is bounded by ``_memory_governor``: a tree that does not fit in the memory the host has free is returned to its caller and not stored, so the next
scanner that wants it parses it again. The first trees are kept and never evicted (see the governor for why). While ``_one_pass`` runs its checks no tree
or node list is stored: the pass drops each file's tree before it takes the next one.
"""

from __future__ import annotations

import ast
import gc
from pathlib import Path

from tests.test_meta import _memory_governor as governor
from tests.test_meta._one_pass import in_pass

_ABSENT = object()
_SOURCES: dict[Path, str | None] = {}
_TREES: dict[Path, ast.Module | None] = {}
#: Resident bytes of one node of a kept tree (measured on mlframe: 2.6 GB for 9.7M nodes).
_BYTES_PER_NODE = 280


def source_text(path: Path) -> str | None:
    """Read ``path``; returns None on decode/OS errors. The text is kept for the next caller while the memory budget allows."""
    hit = _SOURCES.get(path, _ABSENT)
    if hit is not _ABSENT:
        return hit  # type: ignore[return-value]
    try:
        text: str | None = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        text = None
    if governor.may_keep(2 * len(text or "") + 64):
        _SOURCES[path] = text
    return text


source_text.cache_clear = _SOURCES.clear  # type: ignore[attr-defined]  # the functools.cache interface the tests of this module use


def parsed_ast(path: Path) -> ast.Module | None:
    """AST-parse ``path`` (reusing the kept ``source_text``); returns None on decode/syntax errors. The tree is kept for the next caller while the memory budget allows."""
    hit = _TREES.get(path, _ABSENT)
    if hit is not _ABSENT:
        return hit  # type: ignore[return-value]
    src = source_text(path)
    if src is None:
        return None
    # The collector is paused for the parse: building a tree allocates tens of thousands of nodes, each few-thousand-allocation collection walks all that
    # is already built, and the trees are kept for the whole session. Measured over the repo's 6.7k modules: 13.8 s -> 7.1 s CPU, identical trees.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        tree: ast.Module | None = ast.parse(src, filename=str(path))
    except SyntaxError:
        tree = None
    finally:
        if was_enabled:
            gc.enable()
    already_paid = tree is not None and governor.is_kept(tree)  # the patched ast.parse of conftest kept it and charged for it
    if not in_pass() and (already_paid or governor.may_keep(len(src) * governor.BYTES_PER_SOURCE_CHAR if tree is not None else 64)):
        _TREES[path] = tree
        if tree is not None:
            governor.mark_kept(tree)
    return tree


_NODE_LISTS: dict[int, tuple[ast.AST, list[ast.AST]]] = {}


def _list_cost(node: ast.AST, n_nodes: int) -> int:
    """Bytes a cached node list adds: the pointers only for a node of a kept tree, every node of it for a subtree nothing else keeps (the entry holds it alive)."""
    return n_nodes * (8 if governor.is_kept(node) else _BYTES_PER_NODE)


def walk_cached(tree: ast.AST) -> list[ast.AST]:
    """``list(ast.walk(tree))`` computed once per tree object and shared by every scanner that walks the same cached module, while the memory budget allows.

    The tree is stored beside its node list so the ``id`` key can never be reused by a different, later-allocated tree. An entry keeps its subtree alive, so it is
    charged for every node of it.
    """
    hit = _NODE_LISTS.get(id(tree))
    if hit is None or hit[0] is not tree:
        nodes = list(ast.walk(tree))
        hit = (tree, nodes)
        if not in_pass() and governor.may_keep(_list_cost(tree, len(nodes))):
            _NODE_LISTS[id(tree)] = hit
    return hit[1]


_STATEMENT_NODES = (ast.stmt, ast.excepthandler, ast.match_case)
_STATEMENT_LISTS: dict[int, tuple[ast.AST, list[ast.AST]]] = {}


def walk_statements(node: ast.AST) -> list[ast.AST]:
    """``walk(node)`` restricted to statements, except handlers and match cases, in the same breadth-first order, computed once per node while the memory budget allows.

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
    if not in_pass() and governor.may_keep(_list_cost(node, len(out))):
        _STATEMENT_LISTS[id(node)] = (node, out)
    return out


for _cache in (_SOURCES, _TREES, _NODE_LISTS, _STATEMENT_LISTS):
    governor.register(_cache.clear)
