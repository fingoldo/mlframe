"""CUDA kernel sources must use explicit 64-bit index types (NVRTC on Windows compiles ``long`` as 32 bits)."""
from __future__ import annotations

from pathlib import Path

from py_ci_shared.cuda_kernel_integer_width import assert_cuda_kernel_integer_width

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"


_integer_width = gates.add(assert_cuda_kernel_integer_width, SRC, min_files=500, include_advisory=True)


def test_cuda_kernel_sources_use_explicit_64bit_types():
    """No platform-width ``long`` and no int index product in any CUDA kernel source."""
    _integer_width()
