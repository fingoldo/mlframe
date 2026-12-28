"""Meta-test: variance, skewness and kurtosis are never built from raw power sums that cancel on large-offset data.

The check is the shared py-ci-shared gate ``cancellation_prone_moments`` (see its module docstring for the failure it prevents).
"""

from __future__ import annotations


import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._repo_files import PACKAGE_DIR
from tests.test_meta._gates_pass import gates

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

MLFRAME_DIR = PACKAGE_DIR

# Benchmark scripts and vendored code are not the library's own behaviour.
_EXCLUDE = ("__pycache__", "_benchmarks/", "_vendored/")


def _cancellation_check():
    """The per-file form of :func:`_scan_cancellation`."""
    from py_ci_shared import cancellation_prone_moments as gate

    return gate.assert_cancellation_prone_moments.per_file(MLFRAME_DIR, exclude=_EXCLUDE, min_files=500)


@checked_per_file(_cancellation_check)
def _scan_cancellation():
    """Call the shared gate; registered for the shared pass."""
    run_check(_cancellation_check())


_cancellation = gates.add(_scan_cancellation)


def test_no_cancellation_prone_moments():
    """No library function computes a moment as raw power sum minus squared mean; centre first or use Welford."""
    _cancellation()
