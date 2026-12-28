"""No test may assert on SOURCE TEXT: call the code and assert on what it does.

Memory rule ``feedback_behavioral_tests``: a test that reads prod source and checks a substring passes against dead code, an inverted condition and a comment.
The detector is ``py_ci_shared.source_text_claims``, an AST walk shared by every fingoldo repo. It replaces three local gates here, each of which saw one
spelling: ``inspect.getsource`` (``test_no_inspect_getsource``), ``"literal" in <read_text var>`` with one level of ``_read`` helper
(``test_no_source_text_proxy`` / ``_source_proxy_scan``), and byte positions via ``.find`` / ``.index``. The shared detector sees all three plus aliases, slices
and ``.sql`` files. Parsing a file with ``ast.parse`` and walking it is not a claim: that is how every meta-linter here works.

Whole files whose static checks ARE the intended gate stay in ``_ALLOWLIST`` with the reason each was accepted; an
entry for a file that no longer reads source fails. Everything else that exists is recorded in
``_source_text_baseline.json`` keyed ``file::function::kind``, so a line shift does not re-report it, and a stale key
fails too. Refresh after an intentional change::

    pytest tests/test_meta/test_no_source_text_claims.py --refresh-source-text-baseline
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.source_text_claims import assert_no_new_source_text_claims
from py_ci_shared._core.perfile import checked_per_file, run_check

import pytest

from tests.test_meta._gates_pass import gates
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_TESTS_DIR = Path(__file__).resolve().parents[1]
_BASELINE_PATH = Path(__file__).resolve().parent / "_source_text_baseline.json"

# File -> why its source-text checks are accepted as a whole. Carried over from test_no_inspect_getsource's WHITELIST
# with each group's reason; files that no longer read source were dropped.
_ALLOWLIST: dict[str, str] = {}


def _claim_files() -> list[Path]:
    """Every test module the source-text claim gate reads."""
    return sorted(p for p in repo_files(_TESTS_DIR) if "__pycache__" not in p.parts)


def _source_text_claims_check():
    """The per-file form of :func:`_scan_source_text_claims`."""
    return assert_no_new_source_text_claims.per_file(_claim_files(), _TESTS_DIR, allowlist=_ALLOWLIST, baseline_path=_BASELINE_PATH, min_files=1000)


@checked_per_file(_source_text_claims_check)
def _scan_source_text_claims():
    """Call the shared gate; registered for the shared pass."""
    run_check(_source_text_claims_check())


_source_text_claims = gates.add(_scan_source_text_claims)


def test_no_new_source_text_claims():
    """No test asserts on source text beyond the allowlist and the recorded debt, and neither holds a stale entry."""
    files = _claim_files()
    # ~3600 test modules today; a walk that found fewer than 1000 has stopped reaching the tree.
    assert len(files) >= 1000, f"only {len(files)} test files found under {_TESTS_DIR}; Check _TESTS_DIR"
    _source_text_claims()
