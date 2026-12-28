"""No test sets ``NUMBA_DISABLE_CUDA`` / ``NUMBA_DISABLE_JIT`` in its own process.

numba reads them once into its config cache, so restoring the variable (also through ``monkeypatch.setenv``) leaves every later test of the worker
poisoned. ``tests/feature_selection/fe/adaptive/test_fe_rung_schedule.py`` hit it and then hit it again after a restore-fixture "fix". Use
``CUDA_VISIBLE_DEVICES``, or a subprocess ``env``. The scan is ``py_ci_shared.numba_config_env_mutation``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.numba_config_env_mutation import assert_no_numba_config_env_mutation

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_TESTS_DIR = Path(__file__).resolve().parent.parent

_gate = gates.add(assert_no_numba_config_env_mutation, _TESTS_DIR, min_files=500)


def test_no_new_numba_config_env_mutation():
    """No test module writes a numba config variable into the real process environment."""
    _gate()
