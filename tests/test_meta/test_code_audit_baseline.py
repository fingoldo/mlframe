"""Meta-test: run pyutilz.dev.code_audit's generic AST/SQL scanners against this repo's own source, baseline-driven per this directory's snapshot-style meta-test
convention (see test_no_bare_except.py).

Findings are baselined together (keyed by ``check::file:line``) so pre-existing debt doesn't block adoption -- only a NEW finding fails the test. Refresh with
``--refresh-code-audit-baseline`` after a deliberate change, or add a narrow, commented exclusion in the ``exclude_dirs`` passed below for a confirmed false
positive.

Complements (does not replace) this directory's existing hand-rolled scanners (bare_except, mutable_defaults, console_unicode, etc.) -- those predate
pyutilz.dev.code_audit's centralized versions and check overlapping but not identical patterns. See ``pyutilz/src/pyutilz/dev/code_audit/__init__.py`` for what
this scanner suite additionally catches (default-via-or traps, logged-but-not-escalated excepts, SQL LIMIT-without-ORDER-BY, dead CLI flags, non-idempotent SQL
migrations, duplicate conditions/dict-keys, discarded coroutines). Uses the shared harness in py_ci_shared.code_audit_meta, same as every other consumer.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.code_audit_meta import assert_no_new_code_audit_findings


from tests.test_meta._repo_files import PACKAGE_DIR
from tests.test_meta._gates_pass import gates

MLFRAME_DIR = PACKAGE_DIR
_BASELINE_PATH = Path(__file__).resolve().parent / "_code_audit_baseline.json"

# Mirrors this repo's pytest addopts (--ignore=legacy --ignore=benchmarks --ignore=profiling).
_EXCLUDE_DIRS = frozenset({"legacy", "benchmarks", "profiling", "_benchmarks"})


# Accepted structural matches (no duplicated logic): _pairs_emit.py parent functions call their own extracted parts and score_step4 / _try_gpu_fourier_detect are
# one-call wrappers around another function, so the scanner matches their delegating call sequences, not copied statements.
# Reviewed false positives, accepted in the baseline (the scanner cannot see these raises):
#   bare_except utils/daemon_task.py -- ``except BaseException`` forwards the exception to the future and re-raises any non-``Exception``, so nothing is swallowed.
#   unraised_exception_class feature_selection/filters/_linear_cv_loss.py -- ``_DeviceFitFallbackError`` is raised as ``raise fallback_error()`` in _usability_greedy_clf_batched.py via the parameter.
_audit = gates.add(assert_no_new_code_audit_findings, MLFRAME_DIR, _BASELINE_PATH, exclude_dirs=_EXCLUDE_DIRS)


# The scanners read the files that the shared pass parses. pytest-timeout's thread method ends the whole session, not the test.
@pytest.mark.timeout(14400)
def test_no_new_code_audit_findings():
    """Fail only on NEW code_audit findings vs the committed baseline."""
    _audit()
