"""``logger.debug`` / ``logger.info`` calls pass their values lazily instead of formatting the message first.

An f-string, ``%``, ``+`` or ``.format()`` builds the string at every call even when the level is off, millions of times in a training run.
The scan is ``py_ci_shared.eager_log_format``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.eager_log_format import assert_no_eager_log_format

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"

_gate = gates.add(assert_no_eager_log_format, _SRC, exclude_parts=("__pycache__", "tests", "legacy", "profiling", "explore"), min_files=500)


def test_no_new_eager_log_format_on_debug_or_info():
    """No ``logger.debug``/``logger.info`` call of the package formats its message eagerly."""
    _gate()
