"""The shared ``cuda_launch_geometry`` gate over the whole package: a kernel launch takes its block size from the device, not from a literal tuned on one card.

``pyutilz.performance.gpu_hw_launch`` derives the block (``block_size_for``) and the grid (``launch_1d``) from the device limits and the kernel's own registers and shared memory.
No launch carries a literal block size and there is no baseline: a new one fails. A launch whose geometry the kernel fixes (one warp per item, a shared array sized by the block, a
tile) says so with ``# launch-ok: <reason>``.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared import cuda_launch_geometry as gate

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"


_launch_geometry = gates.add(gate.assert_cuda_launch_geometry, SRC, min_files=500)


def test_no_new_kernel_launch_takes_a_literal_block_size():
    """A launch with a literal block size fails; take the size from the device or mark the launch with the reason its geometry is fixed."""
    _launch_geometry()
