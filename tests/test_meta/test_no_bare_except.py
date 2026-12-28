"""No broad ``except Exception:`` handler swallows the exception silently or logs it only behind a ``verbose`` gate.

A handler that logs only when ``verbose`` is set is invisible at the library's own ``verbose=0`` default. The bare ``except:`` / ``except BaseException:``
half of the rule runs through the code audit (``test_code_audit_baseline.py``). The scan is ``py_ci_shared.verbose_gated_except``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.verbose_gated_except import assert_no_verbose_gated_except

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"

_hidden_handlers = gates.add(assert_no_verbose_gated_except, _SRC, exclude_parts=("__pycache__", "tests", "legacy", "profiling", "explore"), min_files=500)


def test_no_new_verbose_gated_or_silent_except_exception():
    """Every broad ``except Exception:`` handler of the package logs at the default verbosity or re-raises."""
    _hidden_handlers()
