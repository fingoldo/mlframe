"""F1 + F2 + F3 — meta-tests on the meta-test suite itself.

When the suite grows past 10 files, the suite ITSELF becomes a piece of production code worth policing. These tests catch:

  F1. Failure messages without actionable detail, via ``py_ci_shared.fail_message_quality``.
      ``pytest.fail("broken")`` is useless; a message must name a fix verb (``Add``, ``Either``, ``Refresh``, ``Remove``, ...) or carry a ``<placeholder>``. A colon
      or a path no longer counts: every static message contains one, so the looser rule passed all of them without reading a word.

  F2. Meta-tests reaching into private internals of the code they
      police. The whole point of a meta-test is to cover the public contract — if the test imports ``_foo`` from a production module, it's testing implementation, not
      behaviour. Whitelist via ``_PERMITTED_PRIVATE_IMPORTS`` for legitimate cases, checked by ``py_ci_shared.meta_private_imports``, where a permitted entry nothing
      imports fails (e.g. the lazy-proxy meta-test must touch ``_create_lazy_module`` because that IS the surface under test).

  F3. Per-test wall-clock budget. Meta-tests are designed to run in
      seconds — anything > 30 s is a yellow flag (likely accidentally doing work that should live in an integration test). Currently a soft warning emitted to stderr;
      PT-8/PT-9 sub-process tests and PT-2 alias resolution exceed this and are whitelisted.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from py_ci_shared.meta_private_imports import assert_no_private_meta_imports
from py_ci_shared.fail_message_quality import assert_fail_messages_actionable

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

_TEST_META_DIR = Path(__file__).resolve().parent

# Imports of a production private symbol from a meta-test that are legitimate. Each entry is "test_meta_filename::imported_dotted_name".
_PERMITTED_PRIVATE_IMPORTS: set[str] = {
    # GPU kernel gates: each compiles or inspects the kernels of one private module (the kernel factory of the grid-fill check, the launch geometry of the
    # register-pressure registry) and the placeholder table of the contract inventory; these modules and names ARE the surface under test, and they have
    # no public alias because nothing outside the filters package launches them directly.
    "test_cuda_grid_fill::mlframe.feature_selection.filters._cmi_null_strata_gpu",
    "test_cuda_grid_fill::mlframe.feature_selection.filters._family_maxt_cuda_bits",
    "test_cuda_grid_fill::mlframe.feature_selection.filters._fe_batched_mi_cmi_hist",
    "test_cuda_kernel_register_pressure::mlframe.feature_selection.filters._lof_gpu",
    "test_fe_gpu_streaming_contract::mlframe.feature_selection._benchmarks.fe_gpu_coverage_inventory._TYPE_PLACEHOLDERS",
    # The nested-parallel gate tests the guard itself: it calls parallel_kernel_entry and resets the guard's cached concurrency probe, so the private guard
    # module is the surface under test (the module has no public alias, it is the primitive every shared dispatcher enters).
    "test_no_unguarded_nested_parallel::mlframe._numba_parallel_guard",
    # mlframe meta-tests touching internal helpers — these are the surface under audit, so importing the underscore-prefixed name is part of the test's purpose.
    # log_only_except / baseline-debt wave regression tests touching a private helper directly -- each one is a targeted regression test for that exact function, not
    # reachable via the public API.
    # FS_BENCHMARKS_A-1: regression test pinning that _datasets' consumable bindings (SCENARIOS, make_scenario_data, ...) are real module-level attributes, not
    # trapped inside an `if __name__ == "__main__":` guard -- the private module IS the surface under test.
    "test_benchmarks_datasets_importable::mlframe.feature_selection._benchmarks._datasets",
    # The GPU-gated sweep test monkeypatches the sweep's private grid constants and calls its private runner:
    # those are the surface under test (which backend the sweep picks per shape), not reachable via the public API.
    "test_ktc_dispatch_selects_more_than_one_path::mlframe.feature_selection.filters._fe_sufficient_summary_pairs",
    # 2026-09-01 audit meta-tests. Each audits a property of an internal that has no public surface at all -- a fail-closed gate, a latched downgrade flag, a mixin's
    # position in an MRO, the value an except handler substitutes. Reaching them through the public API would run a whole fit to observe one branch, and would not
    # distinguish "the gate held" from "the gate was never reached".
    #
    # The CUDA fault set and the empty-support fallback: the contract is that a PERMANENT fault latches and a
    # transient one does not, which is a property of these two objects and of nothing the public API exposes.
    "test_gates_fail_closed_and_probes_do_not_latch::mlframe.feature_selection.filters._internals",
    "test_gates_fail_closed_and_probes_do_not_latch::mlframe.feature_selection.filters._internals._PERMANENT_CUDA_FAULTS",
    "test_gates_fail_closed_and_probes_do_not_latch::mlframe.feature_selection.filters._mrmr_fit_impl._finalise._finalise_empty_support_fallback",
    "test_gates_fail_closed_and_probes_do_not_latch::mlframe.training._training_loop",
    "test_gates_fail_closed_and_probes_do_not_latch::mlframe.training.cb._cb_pool",
    # A mixin's ORDER in the bases is invisible from outside the class; sklearn only reads it through the MRO,
    # which is exactly what this asserts, and the mixin itself is internal by design.
    "test_sklearn_mixins_come_first::mlframe.feature_selection.filters.mrmr._mrmr_class_transform._MRMRTransformMixin",
    # The value an except handler substitutes is observable only by driving that handler, and this helper's
    # failure branch is not reachable through any public entry point.
    "test_swallowed_failures_substitute_non_neutral_values::mlframe.feature_selection.filters._group_distance_fe._wasserstein_quantile_approx",
    # These tests force the failing branch INSIDE the module that swallows (a patched kernel or probe), then read the warning that module logs or the value its
    # handler substitutes; the swallow site has no public entry that reaches it without a full fit, and the module object is what gets patched and logged under.
    "test_swallowed_failures_are_audible::mlframe.feature_selection.filters._mi_greedy_cmi_fe",
    "test_swallowed_failures_are_audible::mlframe.feature_selection.filters._orthogonal_adaptive_arity_fe",
    "test_swallowed_failures_are_audible::mlframe.feature_selection.filters._fallback_probe",
    "test_swallowed_failures_are_audible::mlframe.feature_selection.filters._mrmr_fit_impl._assign_support_tail",
    "test_swallowed_failures_are_audible::mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy._group1._raw_is_significant_or_permissive",
    "test_swallowed_failures_substitute_non_neutral_values::mlframe.feature_selection.filters._binned_numeric_agg_redundancy",
    "test_swallowed_failures_substitute_non_neutral_values::mlframe.feature_selection.filters._fe_batched_mi",
    "test_swallowed_failures_substitute_non_neutral_values::mlframe.feature_selection.filters._mi_greedy_cmi_fe",
    # The registration flag is module-level state; the contract under test is that a TRANSIENT registration
    # failure leaves it unset so a later call retries, which cannot be seen from the cache's public getter.
    # The probe's verdict is captured at import, so the test snapshots and restores the real module object by its dotted
    # name around a re-import; there is no public handle on an import-time probe.
    # The mrmr default-scorer whitelist and the setstate legacy-default table are themselves the contract each of these tests audits. The whitelist says which values
    # the shipped default is allowed to take, and the table says which fitted attributes an older pickle may arrive without; neither is reachable through the
    # estimator's public surface, and asserting on a copy of either would pass while the real one drifted.
    "test_default_scorer_choice_is_deliberate::mlframe.feature_selection.filters.mrmr._mrmr_param_constants._VALID_FE_HYBRID_ORTH_DEFAULT_SCORERS",
    "test_every_fitted_attr_is_setstate_safe::mlframe.feature_selection.filters.mrmr._mrmr_setstate_defaults._SETSTATE_LEGACY_DEFAULTS",
    # The best-effort marker audit counts `# best-effort:` sites across the preprocessing-extension stages. One of the three (the PySR symbolic-FE stage) was carved
    # into its own private sibling, taking its marker with it, so the audit has to read BOTH modules or it under-counts. The private modules are the surface under
    # audit here, exactly like the parent module already whitelisted for this test.
    # The probe runs at IMPORT and caches its verdict; re-importing the module is the only way to observe that a transient
    # fault is not latched, so the test must name it.
    "test_config_dataclass_defaults_match_ctor::mlframe.feature_selection.filters.mrmr._mrmr_config_dataclasses._CONFIG_ATTR_FIELD_MAPS",
    "test_config_dataclass_defaults_match_ctor::mlframe.feature_selection.filters.mrmr._mrmr_config_dataclasses._HYBRID_ORTH_FIELD_MAP",
    "test_config_dataclass_defaults_match_ctor::mlframe.feature_selection.filters.mrmr._mrmr_config_dataclasses._HYBRID_ORTH_SCORERS_FIELD_MAP",
    "test_x_architecture_api_consistency_fixes::mlframe.calibration._post_train_calibrators",
    "test_x_architecture_api_consistency_fixes::mlframe.training.baselines._dummy_baseline_compute",
    "test_x_architecture_api_consistency_fixes::mlframe.training.honest_diagnostics._derive_seed",
    "test_calibration_monotonicity::mlframe.training.trainer._PerClassIsotonicCalibrator",
    "test_memory_budgets::mlframe.training.helpers._predict_from_probs",
    "test_metric_invariants::mlframe.training.helpers._predict_from_probs",
    "test_reproducibility::mlframe.training.helpers._predict_from_probs",
    "test_utility_fuzz::mlframe.training.helpers._canonical_predict_proba_shape",
    "test_utility_fuzz::mlframe.training.helpers._predict_from_probs",
    # Source-text-audit round 1 (2026-09-12): the whole point of these ten sites was converting them FROM asserting on source text TO calling the real private
    # function and asserting on its real return value + log record -- each one is a dev-only `_benchmarks/` helper with no public wrapper at all, so the private name
    # IS the only surface that exists to test.
    # Each name below is a private helper whose except handler is the surface under test: the handler's log record or
    # substituted value is only observable by driving that helper directly, not by a public fit or predict call.
    "test_gates_fail_closed_and_probes_do_not_latch::mlframe.feature_selection.filters._mrmr_fit_impl._fallback_maxt",
    # Module-level locks and caches are the object whose thread-safety is under test; the cache is only reachable
    # through its module attribute, not through a public getter.
    "test_module_cache_locks_under_threads::mlframe.feature_selection.filters._family_maxt_gate",
    "test_module_cache_locks_under_threads::mlframe.metrics.regression._regression_deviance",
    "test_module_cache_locks_under_threads::mlframe.training.core._setup_helpers_pipeline_cache",
}


def _meta_test_files() -> list[Path]:
    """Every ``test_*.py`` file under ``tests/test_meta/`` except this one."""
    out: list[Path] = []
    for py in _TEST_META_DIR.glob("test_*.py"):
        if py.name == Path(__file__).name:
            continue
        out.append(py)
    return sorted(out)


# ---------------------------------------------------------------------------
# F1 — actionable failure messages
# ---------------------------------------------------------------------------


_fail_messages = gates.add(assert_fail_messages_actionable, _TEST_META_DIR, exclude=(Path(__file__).name,), min_audited=10)


def test_every_pytest_fail_call_has_actionable_text() -> None:
    """F1: every static ``pytest.fail(...)`` message in the meta-test directory names a fix verb or a placeholder."""
    _fail_messages()


# ---------------------------------------------------------------------------
# F2 — no private internals reached into without justification
# ---------------------------------------------------------------------------


_meta_private_imports = gates.add(
    assert_no_private_meta_imports,
    _TEST_META_DIR, ("mlframe", "pyutilz"), permitted=_PERMITTED_PRIVATE_IMPORTS, exclude=(Path(__file__).name,), any_segment=False, min_files=100,
)


def test_meta_tests_dont_reach_private_internals():
    """F2: a private import from a meta-test needs a permitted entry with its reason, and a permitted entry nothing imports fails."""
    _meta_private_imports()


# ---------------------------------------------------------------------------
# F3 — per-meta-test wall-clock budget (advisory)
# ---------------------------------------------------------------------------

# Tests permitted above the soft wall-clock budget (in seconds).
_PERF_BUDGET_OVERRIDES: dict[str, float] = {
    # Walks every config + corpus across mlframe — many aliases.
    "test_subconfig_wiring_parity": 90.0,
    "test_config_field_consumption": 30.0,
    "test_metric_invariants": 30.0,
    "test_dead_helpers": 30.0,
    "test_api_stability": 30.0,
}
_DEFAULT_PERF_BUDGET_S = 10.0


def test_perf_budget_overrides_are_documented():
    """Static check: any test in ``_PERF_BUDGET_OVERRIDES`` corresponds to an actual file in the meta-test directory. Catches a stale override after a rename."""
    test_stems = {p.stem for p in _meta_test_files()}
    stale = [k for k in _PERF_BUDGET_OVERRIDES if k not in test_stems]
    if stale:
        pytest.fail(f"_PERF_BUDGET_OVERRIDES has entries for {stale} which no longer exist in the meta-test dir — clean up after rename")
