"""Unpickling and other code-executing loads in src/mlframe must be allowlisted, verified or marked."""
from __future__ import annotations

from pathlib import Path

from py_ci_shared.unsafe_deserialization import assert_unsafe_deserialization

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"


_unsafe_loads = gates.add(assert_unsafe_deserialization, SRC, min_files=500, exclude=("__pycache__", "/_benchmarks/"))


def test_no_unsafe_deserialization_in_package():
    """No unguarded pickle/dill/torch.load/yaml.load in the package (benchmarks excluded)."""
    _unsafe_loads()
