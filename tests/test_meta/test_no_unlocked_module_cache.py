"""Every module-level dict that functions mutate is locked, in its own module and from every other one.

Concurrent ``.fit()`` under joblib ``backend="threading"`` is supported, and an unlocked module-level cache races there: lost updates, or a double close
of a cached resource. Three shapes are refused: a mutated dict in a module with no lock at all, a mutation outside ``with`` in a module that has one, and
a mutation of another module's dict. The scan is ``py_ci_shared.module_dict_locking``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.module_dict_locking import assert_module_dict_locking

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"

_unlocked_mutations = gates.add(
    assert_module_dict_locking, _SRC, exclude_parts=("__pycache__", "tests", "legacy", "profiling", "explore", "_benchmarks"), min_files=500
)


def test_no_module_level_dict_is_mutated_without_a_lock():
    """No function of the package mutates a module-level dict without a lock."""
    _unlocked_mutations()
