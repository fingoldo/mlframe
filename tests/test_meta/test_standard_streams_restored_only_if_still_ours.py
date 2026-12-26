"""Meta-test: code that swaps ``sys.stdout``/``sys.stderr`` restores them only while its own stream is still installed.

The check is the shared py-ci-shared gate ``standard_stream_restore`` (see its module docstring for the failure it prevents). The runtime half lives in
``tests/conftest.py``: ``_restore_closed_standard_streams`` fails the test that leaves a stream replaced, and resets a stream an earlier test left closed so one
leak cannot error every later test on the worker.
"""

from __future__ import annotations

from pathlib import Path

import mlframe

import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

MLFRAME_DIR = Path(mlframe.__file__).resolve().parent

# Benchmark scripts silence a library's chatter around a timing loop and are not imported by the package.
_EXCLUDE = ("__pycache__", "/legacy/", "/profiling/", "/explore/", "/_benchmarks/")


def _stream_restores_check():
    """The per-file form of :func:`_scan_stream_restores`."""
    from py_ci_shared import standard_stream_restore as gate

    return gate.assert_standard_streams_restored_only_if_still_ours.per_file([MLFRAME_DIR], exclude=_EXCLUDE, min_files=500)


@checked_per_file(_stream_restores_check)
def _scan_stream_restores():
    """Call the shared gate; registered for the shared pass."""
    run_check(_stream_restores_check())


_stream_restores = gates.add(_scan_stream_restores)


def test_no_unconditional_stream_restore_in_the_library():
    """Every swap of sys.stdout/sys.stderr under src/ restores only while its own stream is still installed."""
    _stream_restores()
