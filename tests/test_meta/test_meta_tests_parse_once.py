"""No meta-test parses the corpus by itself: each is a per-file check of the shared pass, so a file is parsed once for all of them.

The scan is ``py_ci_shared.meta_tests_parse_once``; a parse that is not of the corpus says so with ``# one-parse-ok: <reason>`` on its line.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.meta_tests_parse_once import assert_meta_tests_parse_once

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]

_META_DIR = Path(__file__).resolve().parent

# the modules that build the shared pass and its parse cache
_PASS_MODULES = ("_one_pass.py", "_shared_ast_cache.py", "_gates_pass.py", "conftest.py")

_own_parses = gates.add(assert_meta_tests_parse_once, _META_DIR, parsers=("parsed_ast",), exempt=_PASS_MODULES, min_files=100)


def test_no_meta_test_parses_the_corpus_by_itself():
    """Every meta-test reads the corpus through the shared pass."""
    _own_parses()
