"""Meta-test: a digest or cache-key builder never returns one constant from its except handler.

The check is the shared py-ci-shared gate ``constant_fallback_cache_key`` (see its module docstring for the failure it prevents).
"""

from __future__ import annotations

from pathlib import Path

import mlframe

import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

MLFRAME_DIR = Path(mlframe.__file__).resolve().parent

# Benchmark scripts and vendored code are not the library's own behaviour.
_EXCLUDE = ("__pycache__", "_benchmarks/", "_vendored/")


def _constant_key_check():
    """The per-file form of :func:`_scan_constant_key`."""
    from py_ci_shared import constant_fallback_cache_key as gate

    return gate.assert_constant_fallback_cache_key.per_file(MLFRAME_DIR, exclude=_EXCLUDE, min_files=500)


@checked_per_file(_constant_key_check)
def _scan_constant_key():
    """Call the shared gate; registered for the shared pass."""
    run_check(_constant_key_check())


_constant_key = gates.add(_scan_constant_key)


def test_no_constant_fallback_cache_key():
    """No key builder collapses distinct failing inputs onto a single constant key."""
    _constant_key()
