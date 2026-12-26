"""A failed hardware probe must not be persisted: a transient driver fault would pin the host to CPU forever."""
from __future__ import annotations

from pathlib import Path

from py_ci_shared.persisted_negative_probe import assert_persisted_negative_probe

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

SRC = Path(__file__).resolve().parents[2] / "src" / "mlframe"


_negative_probe = gates.add(assert_persisted_negative_probe, SRC, min_files=500)


def test_no_persisted_negative_hardware_probe():
    """No broad except handler persists a negative GPU/device probe result."""
    _negative_probe()
