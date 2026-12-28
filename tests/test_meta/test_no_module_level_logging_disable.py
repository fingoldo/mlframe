"""No test module calls ``logging.disable(...)`` at import time without restoring it.

The call is process wide, so under pytest-xdist it silences every later test of the worker: thirteen modules carried it and three CI failures in unrelated
files came from them. Call it in a module-scoped autouse fixture and restore ``logging.NOTSET`` after ``yield``. The scan is
``py_ci_shared.module_level_logging_disable``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.module_level_logging_disable import assert_no_module_level_logging_disable

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_TESTS_DIR = Path(__file__).resolve().parent.parent

_gate = gates.add(assert_no_module_level_logging_disable, _TESTS_DIR, min_files=500)


def test_no_new_module_level_logging_disable():
    """No test module disables logging at import time for good."""
    _gate()
