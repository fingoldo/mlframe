"""Conftest for tests/test_meta/ - register --refresh-* baseline flags.

Several meta-tests in this directory implement a "snapshot" pattern: they compare current state against a frozen baseline file and fail when net new offenders
are introduced. Each such test exposes a CLI flag like ``--refresh-foo-baseline`` which (a) overwrites the baseline file from current state and (b) makes the
test pass that same run.

Each individual test probes ``sys.argv`` to detect its own flag, but pytest itself (in --strict-config mode) refuses unknown CLI args before they reach test
code. Register all the refresh flags here as no-op options so pytest accepts them on the command line; the tests then read them from sys.argv as before.
"""

from __future__ import annotations

import os

import pytest
from py_ci_shared.meta_memory_budget import memory_budget_fixture, parse_budget_fixture

from tests.test_meta._gates_pass import gates

# The shared pass parses each file once and drops its tree, so the parse cache of py_ci_shared only has to hold the few files that gates come back to.
os.environ.setdefault("PY_CI_SHARED_PARSE_CACHE_MB", "64")

# A meta-test that holds the corpus instead of reading it through the shared pass fails here and is named.
meta_memory_budget = memory_budget_fixture(limit_mb=256, shared_pass_limit_mb=1024)

# A gate called outside the shared pass parses its files again; it fails here and is named. The limit leaves room for the self-tests that write a few files.
meta_parse_budget = parse_budget_fixture(limit=25)

_REFRESH_FLAGS = [
    "--refresh-api-snapshot",
    "--refresh-annotation-baseline",
    "--refresh-nondiscriminating-assert-baseline",
    "--refresh-audit-metadata-baseline",
    "--refresh-bare-except-baseline",
    "--refresh-console-unicode-baseline",
    "--refresh-cross-module-dict-mutation-baseline",
    "--refresh-function-complexity-baseline",
    "--refresh-debt-baseline",
    "--refresh-docstring-baseline",
    "--refresh-env-write-restore-baseline",
    "--refresh-fe-budget-conflict-baseline",
    "--refresh-fe-noop-copy-baseline",
    # py_ci_shared.loc_budget's own flag for _loc_over_1k_baseline.json; unregistered, the documented refresh command
    # was rejected by pytest before the test could read it.
    "--refresh-loc-budget-baseline",
    "--refresh-mojibake-baseline",
    "--refresh-module-env-mutation-baseline",
    "--refresh-orth-fe-recipes-no-freeze-baseline",
    "--refresh-pydoclint-baseline",
    "--refresh-resource-handle-baseline",
    "--refresh-source-text-baseline",
    "--refresh-single-shot-timing-baseline",
    "--refresh-stale-not-wired-docstring-baseline",
    "--refresh-tick-isinstance-baseline",
    "--refresh-unprotected-treeexplainer-baseline",
]


def pytest_addoption(parser):
    """Register every ``--refresh-*-baseline`` flag as a no-op boolean toggle."""
    for flag in _REFRESH_FLAGS:
        # action=store_true so each flag is a boolean toggle; default off. The tests themselves check sys.argv for the literal flag string, so we don't need to expose the
        # parsed value via a fixture.
        try:
            parser.addoption(flag, action="store_true", default=False, help=f"meta-test snapshot refresh: {flag}")
        except ValueError:
            # already registered elsewhere; ignore
            pass
    from py_ci_shared.code_audit_meta import register_refresh_option

    register_refresh_option(parser)  # --refresh-code-audit-baseline, shared with every other consumer

    from py_ci_shared.readme_env_var_parity import register_refresh_option as register_readme_env_var_refresh_option

    register_readme_env_var_refresh_option(parser)  # --refresh-readme-env-var-baseline, shared with every other consumer

    from py_ci_shared.uncalled_functions import register_refresh_option as register_uncalled_functions_refresh_option

    register_uncalled_functions_refresh_option(parser)  # --refresh-uncalled-functions-baseline, shared with every other consumer

    from py_ci_shared.content_hash_version_bump_gate import register_refresh_option as register_content_hash_refresh_option

    register_content_hash_refresh_option(parser)  # --refresh-content-hash-version-baseline

    from py_ci_shared._core import register_refresh_options  # the documented consumer entry point (README, Baselines)
    from py_ci_shared.import_cycles import REFRESH_FLAG as IMPORT_CYCLES_FLAG
    from py_ci_shared.no_xfail_to_defer import REFRESH_FLAG as XFAIL_FLAG

    from py_ci_shared.cuda_block_slack_declared import REFRESH_FLAG as CUDA_SLACK_FLAG
    from py_ci_shared.cuda_memory_share_gates import REFRESH_FLAG as CUDA_SHARE_FLAG

    register_refresh_options(parser, [IMPORT_CYCLES_FLAG, XFAIL_FLAG, CUDA_SLACK_FLAG, CUDA_SHARE_FLAG])  # _import_cycles_baseline.json, _xfail_baseline.json, the two _cuda_* baselines


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_collection_modifyitems(items):
    """Share the gate pass out over the xdist workers and keep it to the gates that the selected tests use."""
    gates.share_out(items)  # before pytest-xdist reads the groups
    yield
    gates.keep_selected(items)  # after -k / -m deselection


@pytest.fixture(autouse=True)
def cleanup_memory():
    """Override the root ``cleanup_memory``: no full ``gc.collect()`` after each meta-test.

    Meta-tests allocate no GPU buffers or large frames, and a collection walks every live object of the process.
    """
    yield
