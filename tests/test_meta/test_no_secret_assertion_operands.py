"""No test assertion has an environment value or a resolved DSN as an operand, because pytest prints operands.

``assert "K" not in os.environ`` prints ``repr(os.environ)`` when it fails, every value of the environment included. The safe shape folds the value to a bool before the assert
(``unset = "K" not in os.environ`` then ``assert unset``). The check is py-ci-shared's ``secret_assertion_operands``; the allowlist is empty, so nothing is excused.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

REPO_ROOT = Path(__file__).resolve().parents[2]
_MIN_TEST_FILES = 3000  # the scanned tree has about 5600 files; the floor stops a moved tests/ from passing vacuously


def _secret_operands_check():
    """The per-file form of :func:`_scan_secret_operands`."""
    from py_ci_shared.secret_assertion_operands import assert_no_secret_assertion_operands

    return assert_no_secret_assertion_operands.per_file([REPO_ROOT / "tests"], root=REPO_ROOT, min_files=_MIN_TEST_FILES)


@checked_per_file(_secret_operands_check)
def _scan_secret_operands():
    """Call the shared gate; registered for the shared pass."""
    run_check(_secret_operands_check())


_secret_operands = gates.add(_scan_secret_operands)


def test_no_assertion_prints_an_environment_value():
    """Every assertion under ``tests/`` is free of ``os.environ`` and DSN-resolver operands."""
    _secret_operands()
