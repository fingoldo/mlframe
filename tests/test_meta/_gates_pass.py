"""The one shared pass of the py_ci_shared gates that scan many Python files.

A test module registers a gate at import with ``handle = gates.add(gate, ...)`` and its test calls ``handle()``. The first handle called runs every
registered gate that a selected test uses, in step, so that each file is parsed once for all of them. ``conftest`` tells the pass which tests are selected.
"""

from __future__ import annotations

import ast

from pathlib import Path
from collections.abc import Callable, Iterable
from typing import Any, Optional, TypeVar

from py_ci_shared._core.lockstep import SharedPass
from py_ci_shared._core.packed import FileFacts
from py_ci_shared._core.perfile import FileCheck, checked_per_file, run_check
from py_ci_shared._core.scan import ParsedFile, ScanResult

_T = TypeVar("_T")

__all__ = ["add_scan", "file_check", "gates", "pass_scan", "text_of", "tree_of", "universal_newlines"]


def universal_newlines(source: str) -> str:
    """``parsed.source`` as ``Path.read_text`` returns it: the pass keeps the file's own line endings."""
    return source.replace("\r\n", "\n").replace("\r", "\n")


def file_check(
    files: Callable[[], Iterable[Path]],
    check: Callable[[ParsedFile], _T],
    finish: Optional[Callable[[dict], Any]] = None,
    *,
    skip_unparsed: bool = False,
) -> FileCheck:
    """A scanner of this repo as a per-file check: ``finish`` gets ``{file: check(parsed)}`` in the order ``files()`` listed them.

    ``check`` must not return a tree or a node: the tree of a file is dropped before the next one is parsed. A file that cannot be read or parsed
    fails the check, or with ``skip_unparsed`` is left out of the result.
    """
    listed = list(files())
    found: FileFacts = FileFacts(listed)  # packed: a hundred checks hold theirs until the walk is over

    def visit(parsed: ParsedFile) -> None:
        """Check one file, keeping only what `check` returned."""
        found.note(parsed.path, check(parsed))

    def done(scan: ScanResult) -> Any:
        """Hand the per-file results to `finish` in listing order."""
        if not skip_unparsed:
            scan.check_unparsed()
        found.leave_out(problem.path for problem in scan.unparsed)
        return found if finish is None else finish(found.as_dict())

    return FileCheck(listed, visit, done, min_files=0)


gates = SharedPass()


def add_scan(
    files: Callable[[], Iterable[Path]],
    check: Callable[[ParsedFile], Any],
    finish: Optional[Callable[[dict], Any]] = None,
    *,
    skip_unparsed: bool = False,
) -> Callable[[], Any]:
    """Register :func:`file_check` with the shared pass; returns the handle a test calls for the result."""

    def factory() -> FileCheck:
        """The per-file form of this scanner."""
        return file_check(files, check, finish, skip_unparsed=skip_unparsed)

    @checked_per_file(factory)
    def scan() -> Any:
        """Run the scanner by itself."""
        return run_check(factory())

    return gates.add(scan)


# the file the pass is visiting for a `pass_scan` check, which is what `tree_of` and `text_of` answer from
_visited: "list[ParsedFile]" = []


def _current(path: Path) -> ParsedFile:
    """The file being visited, which must be `path`: a check never reads a second file by itself."""
    if not _visited or _visited[-1].path != path:
        raise LookupError(f"{path} is not the file the shared pass is visiting; collect what is needed from it in its own visit")
    return _visited[-1]


def tree_of(path: Path) -> ast.Module:
    """The pass's own parse of the file being visited."""
    return _current(path).tree


def text_of(path: Path) -> str:
    """The text of the file being visited, with universal newlines."""
    return universal_newlines(_current(path).source)


class _PassScan:
    """One check's results, computed by the shared pass."""

    def __init__(self, handle: Callable[[], Any]) -> None:
        self._handle = handle
        self.shared_pass, self.check_name = handle.shared_pass, handle.check_name  # type: ignore[attr-defined]  # how the pass sees that a test uses this check

    def results(self) -> dict:
        """``{file: check(file)}`` for every file that parsed, in listing order."""
        return dict(self._handle().as_dict())


def pass_scan(files: Callable[[], Iterable[Path]], check: Callable[[Path], Any], *, skip_unparsed: bool = True) -> _PassScan:
    """Register ``check(path)`` with the shared pass; the check reads its file through `tree_of` and `text_of`."""

    def visit(parsed: ParsedFile) -> Any:
        """Run `check` with `parsed` as the file being visited."""
        _visited.append(parsed)
        try:
            return check(parsed.path)
        finally:
            _visited.pop()

    return _PassScan(add_scan(files, visit, skip_unparsed=skip_unparsed))
