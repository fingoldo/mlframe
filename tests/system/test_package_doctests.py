"""The examples in the docstrings of the package."""

from __future__ import annotations

import doctest

from py_ci_shared.package_doctests import assert_package_doctests_pass


def test_package_doctests_pass():
    """The examples in docstrings run and print what they say.

    Nothing ran them before: the first run failed 26 of 80, every one a documentation error (undefined names,
    stale API, missing expected output, a `>>>` where `...` belonged). Modules under `_benchmarks` are skipped:
    they are scripts that execute on import. The floor keeps deleting examples from turning this green.
    """
    assert_package_doctests_pass("mlframe", skip_parts=("_benchmarks",), min_examples=100, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
