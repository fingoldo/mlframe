"""No ``np.asarray(x).shape[0]`` / ``len(np.asarray(x))``: a copy made only to read a size.

On a lazy device-backed array (``LazyHostCodes``) that is a full device-to-host transfer of the column. Use ``length_of`` / ``size_of`` of
``filters/_lazy_host_codes.py``, read ``.shape`` directly, or mark a host argument ``# length-ok: <reason>``. The scan is
``py_ci_shared.array_copy_for_size``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.array_copy_for_size import assert_no_array_copy_for_size

from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

_SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"

_gate = gates.add(assert_no_array_copy_for_size, _SRC, exclude_parts=("__pycache__", "tests", "legacy", "profiling", "explore", "_benchmarks"), min_files=500)


def test_no_new_copy_made_only_to_read_a_size():
    """No expression of the package copies an array only to read its size."""
    _gate()
