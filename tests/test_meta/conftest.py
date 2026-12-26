"""Conftest for tests/test_meta/ - register --refresh-* baseline flags.

Several meta-tests in this directory implement a "snapshot" pattern: they compare current state against a frozen baseline file and fail when net new offenders
are introduced. Each such test exposes a CLI flag like ``--refresh-foo-baseline`` which (a) overwrites the baseline file from current state and (b) makes the
test pass that same run.

Each individual test probes ``sys.argv`` to detect its own flag, but pytest itself (in --strict-config mode) refuses unknown CLI args before they reach test
code. Register all the refresh flags here as no-op options so pytest accepts them on the command line; the tests then read them from sys.argv as before.
"""

from __future__ import annotations

import ast
import gc
import os

import pytest
from py_ci_shared.meta_memory_budget import memory_budget_fixture

from tests.test_meta import _memory_governor as governor
from tests.test_meta._gates_pass import gates

# Every meta-test scans the same few thousand source files, each with its own ``ast.parse`` and ``ast.walk`` of the whole module. Parsing a given file's text once
# and walking each tree once for the whole run serves all of them, including the shared py_ci_shared / pyutilz scanners that call ``ast.parse`` themselves. Only
# module-sized sources are shared; the small snippets detector tests parse stay private, so a test that rewrites its own tree never touches a shared one.
_SHARE_MIN_CHARS = 2000
_real_parse = ast.parse
_real_walk = ast.walk
_PARSED: dict[str, ast.AST] = {}
_SHARED_IDS: set[int] = set()
_WALKS: dict[int, list[ast.AST]] = {}


def _parse_module_paused(source, filename):
    """The real ``ast.parse`` of one module with the cyclic collector paused: every tree is kept for the whole run, so each collection that a
    parse's allocations trigger would otherwise walk all the trees built so far (paired CPU over the repo's 6.7k modules: 13.8 s -> 7.1 s)."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _real_parse(source, filename)
    finally:
        if was_enabled:
            gc.enable()


def _shared_parse(source, filename="<unknown>", mode="exec", *, type_comments=False, feature_version=None, **kwargs):
    """``ast.parse`` that returns the same tree for the same module text (exec mode, default flags)."""
    if mode == "exec" and isinstance(source, str) and len(source) >= _SHARE_MIN_CHARS and not type_comments and feature_version is None and not kwargs:
        tree = _PARSED.get(source)
        if tree is None:
            tree = _parse_module_paused(source, filename)
            if governor.may_keep(len(source) * governor.BYTES_PER_SOURCE_CHAR):
                _PARSED[source] = tree
                _SHARED_IDS.add(id(tree))
                governor.mark_kept(tree)
        return tree
    return _real_parse(source, filename, mode, type_comments=type_comments, feature_version=feature_version, **kwargs)


def _shared_walk(node):
    """``ast.walk`` that walks a shared module tree once and replays the node list afterwards, while the memory budget allows."""
    if id(node) in _SHARED_IDS:
        nodes = _WALKS.get(id(node))
        if nodes is None:
            nodes = list(_real_walk(node))
            if governor.may_keep(len(nodes) * 8):
                _WALKS[id(node)] = nodes
        return iter(nodes)
    return _real_walk(node)


def _clear_shared_trees() -> None:
    """Drop the shared trees, their node lists and the parse cache of py_ci_shared that holds the same trees."""
    _PARSED.clear()
    _SHARED_IDS.clear()
    _WALKS.clear()
    try:
        from py_ci_shared._core.source import clear_parse_cache
    except ImportError:
        return
    clear_parse_cache()


governor.register(_clear_shared_trees)
# py_ci_shared keeps its own parse cache, sized from the TOTAL memory of the host (half, at most 8 GiB). Bound it by the share of what is free now, so the two caches together stay in budget.
os.environ.setdefault("PY_CI_SHARED_PARSE_CACHE_MB", str(governor.parse_cache_share_mb()))
_audit_cap = governor.audit_workers_cap()
if _audit_cap is not None:
    os.environ.setdefault("PY_CI_SHARED_AUDIT_MAX_WORKERS", str(_audit_cap))

ast.parse = _shared_parse
ast.walk = _shared_walk

# A meta-test that holds the corpus instead of reading it through the shared pass fails here and is named.
meta_memory_budget = memory_budget_fixture(limit_mb=256, shared_pass_limit_mb=1024)

_REFRESH_FLAGS = [
    "--refresh-api-snapshot",
    "--refresh-asarray-length-baseline",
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
    "--refresh-logger-baseline",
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


@pytest.hookimpl(trylast=True)  # after -k / -m deselection
def pytest_collection_modifyitems(items):
    """Keep the shared gate pass to the gates that the selected tests use."""
    gates.keep_selected(items)


@pytest.fixture(autouse=True)
def cleanup_memory():
    """Override the root ``cleanup_memory``: no full ``gc.collect()`` after each meta-test.

    Meta-tests allocate no GPU buffers or large frames, but the shared parse cache keeps every source file's AST alive
    (3.7M objects after one check), so the root fixture's per-test ``gc.collect()`` walked all of them: 5.5 s of teardown
    per test, about 7 of test_shared_checks_wired.py's 12 minutes. The cache is meant to live for the session anyway.
    """
    yield
