"""No test module trains a model while it is being imported.

Every shard imports every test module to collect it, so a fit at import time is paid by all shards before the first test, outside any
test timeout. One full fit there kept the macOS shards in collection until the job cap cancelled them, three hours with nothing run.
A one-off setup belongs in a fixture, which runs only when a test that needs it is selected. The scan is ``py_ci_shared.fit_at_test_module_import``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.fit_at_test_module_import import DEFAULT_HEAVY_CALLS, assert_no_fit_at_test_module_import

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_TESTS_ROOT = Path(__file__).resolve().parents[1]

_import_time_fits = gates.add(
    assert_no_fit_at_test_module_import,
    _TESTS_ROOT,
    heavy_calls=(*DEFAULT_HEAVY_CALLS, "train_mlframe_models_suite"),
    name_calls=True,
    follow_helpers=True,
    min_files=500,
)


def test_no_test_module_trains_a_model_at_import():
    """Collecting the suite runs no fit: no module-level statement of any test file trains."""
    _import_time_fits()
