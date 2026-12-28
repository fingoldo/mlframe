"""No function passed to ``joblib.delayed`` runs ``from X import name`` in its body.

Two threads racing on a partially initialised module leave the name unbound; a per-fold ``except Exception`` then turned the ``NameError`` into a silent
NaN (TVT 2026-05-21). Hoist the import to module top, or mark the line ``# joblib-import-race-ok``. The scan is the import rule of
``py_ci_shared.module_cache_thread_safety``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.module_cache_thread_safety import RULE_IMPORT, assert_thread_safe_module_caches

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"

_gate = gates.add(assert_thread_safe_module_caches, _SRC, rules=(RULE_IMPORT,), min_files=500)


def test_no_lazy_from_imports_inside_joblib_delayed_callees():
    """No ``delayed`` callee of the package imports a name per task."""
    _gate()
