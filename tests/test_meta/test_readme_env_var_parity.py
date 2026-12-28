"""Meta-test: every environment variable production code reads via ``os.environ.get(...)``/``os.getenv(...)`` is documented in docs/ENVIRONMENT_VARIABLES.md.

Uses the baseline/grandfather variant of the shared ``py_ci_shared.readme_env_var_parity``
check: mlframe has no "## Environment variables" section yet, so every var currently
read is grandfathered on first run -- only a NEW undocumented var (introduced after this baseline was captured) fails. Documenting the grandfathered vars is a
separate, deliberate improvement this check doesn't demand up front.

The table itself lives in docs/ENVIRONMENT_VARIABLES.md (moved out of README.md, which only keeps a one-line pointer) -- the shared checker's ``readme_path``
param accepts any markdown file with a matching heading, not literally README.md.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from py_ci_shared.readme_env_var_parity import assert_no_new_undocumented_env_vars, find_env_var_reads
from py_ci_shared._core.perfile import checked_per_file, run_check


import pytest

from tests.test_meta._gates_pass import add_scan, gates
from tests.test_meta._repo_files import PACKAGE_DIR, REPO_ROOT, repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SCRIPT = REPO_ROOT / "scripts" / "gen_environment_variables_doc.py"
_spec = importlib.util.spec_from_file_location("gen_environment_variables_doc", _SCRIPT)
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)

MLFRAME_DIR = PACKAGE_DIR
README_PATH = REPO_ROOT / "docs" / "ENVIRONMENT_VARIABLES.md"
_BASELINE_PATH = Path(__file__).resolve().parent / "_readme_env_var_baseline.json"

# Mirrors this repo's pytest addopts (--ignore=legacy --ignore=benchmarks --ignore=profiling).
_EXEMPT_PATH_FRAGMENTS = ("__pycache__", "tests", "legacy", "benchmarks", "profiling", "explore")


def _production_py_files() -> list[Path]:
    """Every production ``.py`` file under mlframe/, outside tests/legacy/benchmarks/profiling."""
    return [py for py in repo_files(MLFRAME_DIR) if not any(frag in py.parts for frag in _EXEMPT_PATH_FRAGMENTS)]


def _undocumented_env_check():
    """The per-file form of :func:`_scan_undocumented_env`."""
    return assert_no_new_undocumented_env_vars.per_file(
        files=_production_py_files(),
        readme_path=README_PATH,
        baseline_path=_BASELINE_PATH,
        reader_funcs=_gen.READER_FUNCS,
    )


@checked_per_file(_undocumented_env_check)
def _scan_undocumented_env():
    """Call the shared gate; registered for the shared pass."""
    run_check(_undocumented_env_check())


_undocumented_env = gates.add(_scan_undocumented_env)


def test_no_new_undocumented_env_vars():
    """Fail only on an env var read by production code that isn't in the grandfathered baseline.

    The scan also sees names bound to string constants and reads through the package's env helpers, so a switch that
    moves behind ``env_int`` / ``env_flag`` stays covered.
    """
    _undocumented_env()


def _doc_files() -> list[Path]:
    """``_gen.source_files()`` from the one listing of the repository, in the same order."""
    return sorted(repo_files(MLFRAME_DIR), key=lambda path: path.as_posix())


def _doc_reads_check():
    """The per-file form of :func:`_scan_doc_reads`."""
    return find_env_var_reads.per_file(_doc_files(), reader_funcs=_gen.READER_FUNCS, allow_unparsed=True)


@checked_per_file(_doc_reads_check)
def _scan_doc_reads():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_doc_reads_check())


_doc_reads = gates.add(_scan_doc_reads)
_doc_delegated = add_scan(_doc_files, lambda parsed: _gen.delegated_names(parsed.source, parsed.tree), skip_unparsed=True)


def test_environment_variables_doc_is_current():
    """docs/ENVIRONMENT_VARIABLES.md lists what scripts/gen_environment_variables_doc.py generates.

    Line anchors are ignored: an edit that only moves a read inside its file should not turn this red for everyone; a new,
    removed or re-defaulted variable, or one whose first read moved to another file, does.
    """
    import re

    def _rows(text):
        """Strip line-number anchors so rows compare independent of source positions."""
        return re.sub(r"#L\d+\)", ")", text)

    assert _rows(README_PATH.read_text(encoding="utf-8")) == _rows(_gen.render_markdown(_doc_reads(), _doc_delegated())), "run python scripts/gen_environment_variables_doc.py"
