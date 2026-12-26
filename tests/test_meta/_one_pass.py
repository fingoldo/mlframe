"""One pass over the source files for all the meta-tests that check them one file at a time.

A test module registers ``SCAN = one_pass.scan(files, check)`` at import. The first ``SCAN.results()`` runs every registered check: it takes a file,
hands the same parsed tree to each check that wants that file, drops the tree and goes on. So a file is parsed once however many checks read it,
and one tree is held at a time.

The pass parses with the interpreter's own parser, not the caching ``ast.parse`` of ``conftest``, and ``_shared_ast_cache`` keeps
no tree while ``in_pass()`` is true.
"""

from __future__ import annotations

import ast
import gc
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

_active = 0


def in_pass() -> bool:
    """True while the pass is running its checks: a tree parsed now is to be dropped with its file, so no cache may keep it."""
    return _active > 0


def _parse_module(source: str, filename: str) -> ast.Module:
    """``ast.parse`` without any cache in front of it; the collector is paused, a parse's allocations would otherwise make it walk the whole heap."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        tree: ast.Module = compile(source, filename, "exec", ast.PyCF_ONLY_AST, dont_inherit=True)
        return tree
    finally:
        if was_enabled:
            gc.enable()


@contextmanager
def _sharing_one_file() -> Iterator[Callable[[], None]]:
    """While active, equal module texts parse to the same tree and that tree is walked once. Yields the function that forgets the current file."""
    global _active
    real_parse, real_walk = ast.parse, ast.walk
    trees: dict[str, ast.AST] = {}
    walks: dict[int, list[ast.AST] | None] = {}

    def parse(source, filename="<unknown>", mode="exec", **kwargs):
        """``ast.parse`` that gives the current file's tree to every check."""
        if mode != "exec" or kwargs or not isinstance(source, str):
            return real_parse(source, filename, mode, **kwargs)
        tree = trees.get(source)
        if tree is None:
            tree = trees[source] = _parse_module(source, filename)
            walks[id(tree)] = None
        return tree

    def walk(node):
        """``ast.walk`` that walks the current file's tree once."""
        if id(node) not in walks:
            return real_walk(node)
        nodes = walks[id(node)]
        if nodes is None:
            nodes = walks[id(node)] = list(real_walk(node))
        return iter(nodes)

    def forget() -> None:
        """Drop the current file's tree and node list."""
        trees.clear()
        walks.clear()

    ast.parse, ast.walk = parse, walk
    _active += 1
    try:
        yield forget
    finally:
        _active -= 1
        ast.parse, ast.walk = real_parse, real_walk


@contextmanager
def keeping_no_trees() -> Iterator[None]:
    """While active :func:`in_pass` is true, so the module caches keep nothing of a tree that is about to be dropped."""
    global _active
    _active += 1
    try:
        yield
    finally:
        _active -= 1


class Scan:
    """One registered per-file check."""

    def __init__(self, owner: "OnePass", files: Callable[[], Iterable[Path]], check: Callable[[Path], Any]) -> None:
        self._owner = owner
        self.files = files
        self.check = check
        self.found: dict[Path, Any] | None = None
        self.error: BaseException | None = None

    def results(self) -> dict[Path, Any]:
        """``{file: check(file)}`` in the order ``files()`` gave. Raises what the listing or the check raised."""
        if self.found is None and self.error is None:
            self._owner.run()
        if self.error is not None:
            raise self.error
        assert self.found is not None
        return self.found


class OnePass:
    """The registry and the loop."""

    def __init__(self) -> None:
        self._pending: list[Scan] = []

    def scan(self, files: Callable[[], Iterable[Path]], check: Callable[[Path], Any]) -> Scan:
        """Register a per-file check over the files that ``files()`` lists."""
        registered = Scan(self, files, check)
        self._pending.append(registered)
        return registered

    def run(self) -> None:
        """Run every check registered since the last run. A check that raises is dropped and its own test reports the error."""
        scans, self._pending = self._pending, []
        wanted: dict[Path, list[Scan]] = {}
        listed: dict[Scan, list[Path]] = {}
        for scan in scans:
            try:
                listed[scan] = list(scan.files())
                for path in listed[scan]:
                    wanted.setdefault(path, []).append(scan)
                scan.found = {}
            except Exception as exc:
                scan.error = exc
        with _sharing_one_file() as forget:
            for path, takers in wanted.items():
                for scan in takers:
                    if scan.error is None:
                        try:
                            scan.found[path] = scan.check(path)
                        except Exception as exc:
                            scan.error = exc
                forget()
        for scan, paths in listed.items():
            if scan.error is None and scan.found is not None:
                scan.found = {path: scan.found[path] for path in paths}


one_pass = OnePass()
