"""The one shared pass of the py_ci_shared gates that scan many Python files.

A test module registers a gate at import with ``handle = gates.add(gate, ...)`` and its test calls ``handle()``. The first handle called runs every
registered gate that a selected test uses, in step, so that each file is parsed once for all of them. ``conftest`` tells the pass which tests are selected.
"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable, Iterable
from typing import Any, Optional, TypeVar

from py_ci_shared._core.lockstep import SharedPass
from py_ci_shared._core.perfile import FileCheck, checked_per_file, run_check
from py_ci_shared._core.scan import ParsedFile, ScanResult

from tests.test_meta._one_pass import keeping_no_trees

_T = TypeVar("_T")

__all__ = ["add_scan", "file_check", "gates", "universal_newlines"]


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
    found: dict = {}

    def visit(parsed: ParsedFile) -> None:
        """Check one file, keeping only what `check` returned."""
        with keeping_no_trees():
            found[parsed.path] = check(parsed)

    def done(scan: ScanResult) -> Any:
        """Hand the per-file results to `finish` in listing order."""
        if not skip_unparsed:
            scan.check_unparsed()
        in_order = {path: found[path] for path in listed if path in found}
        return in_order if finish is None else finish(in_order)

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
