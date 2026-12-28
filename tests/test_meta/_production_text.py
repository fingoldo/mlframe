"""Which texts occur in the production source: one search of the shared pass instead of a joined copy of the whole package in every test that looks for names."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from tests.test_meta._declared import CONFIGS_FILE

from py_ci_shared._core.perfile import FileCheck, checked_per_file, run_check
from py_ci_shared._core.scan import ParsedFile, ScanResult
from tests.test_meta._gates_pass import gates, universal_newlines
from tests.test_meta._repo_files import PACKAGE_DIR, repo_files

MLFRAME_DIR = PACKAGE_DIR


def production_files() -> list[Path]:
    """Every module of the package outside its ``test`` folders, without ``configs.py``: a field named only by its own declaration has no consumer."""
    return [path for path in repo_files(MLFRAME_DIR) if "test" not in path.parts and path != CONFIGS_FILE]


def found_in_production(texts: Callable[[], Iterable[str]]) -> Callable[[], set[str]]:
    """Register a search with the shared pass; the handle returns those of ``texts()`` that some production module contains."""

    def factory() -> FileCheck:
        """The per-file form: a text that was found is not looked for again."""
        missing = set(texts())
        found: set[str] = set()

        def visit(parsed: ParsedFile) -> None:
            """Move the texts of this module from `missing` to `found`."""
            source = universal_newlines(parsed.source)
            here = {text for text in missing if text in source}
            found.update(here)
            missing.difference_update(here)

        def finish(scan: ScanResult) -> set[str]:
            """The texts found; a scan that lost the package is an error."""
            scan.check_unparsed()
            return set(found)

        return FileCheck(production_files(), visit, finish, min_files=1000)

    @checked_per_file(factory)
    def search() -> set[str]:
        """Run the search by itself."""
        found: set[str] = run_check(factory())
        return found

    return gates.add(search)
