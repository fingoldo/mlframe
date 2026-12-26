"""Meta-test: a function that takes its own seed never seeds a callee with an int literal.

The check is the shared py-ci-shared gate ``hardcoded_seed_in_library`` (see its module docstring for the failure it prevents).
"""

from __future__ import annotations

from pathlib import Path

import mlframe

import pytest

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

MLFRAME_DIR = Path(mlframe.__file__).resolve().parent

# Benchmark scripts and vendored code are not the library's own behaviour.
_EXCLUDE = ("__pycache__", "_benchmarks/", "_vendored/")


def _scan_hardcoded_seed():
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared import hardcoded_seed_in_library as gate

    gate.assert_hardcoded_seed_in_library(MLFRAME_DIR, exclude=_EXCLUDE, min_files=500)


_hardcoded_seed = gates.add(_scan_hardcoded_seed)


def test_no_hardcoded_seed_in_library():
    """No seeded library function discards the caller seed for an int literal."""
    _hardcoded_seed()
