"""Vulture whitelist: confirmed false positives in tests/, not to be re-flagged.

Mirrors ``scripts/vulture_whitelist.py``'s convention (a bare name as an expression
statement counts as a "use" in vulture's model) but scoped to tests/-only names:
pytest fixture parameters that a test never references in its own body (the fixture's setup/teardown side effect IS the point), and monkeypatch/mock
replacement-function parameters kept only to match the real function's calling signature.

This file is never imported by test or production code, only parsed by vulture alongside the real target: ``vulture tests scripts/vulture_whitelist.py
tests/vulture_whitelist.py``.
"""
# ruff: noqa: B018, F821 -- every bare name below is a vulture "use" marker for an
# intentionally-undefined name (vulture's own --make-whitelist convention); this file is never imported or executed, only parsed by vulture, so ruff's real-bugs
# checks (useless expression, undefined name) are false positives here by construction.
# mypy: ignore-errors

# --- pytest fixture params consumed only for their setup/teardown side effect, never referenced in the test body itself (2026-08-04 vulture sweep of tests/). ---
session  # tests/conftest.py pytest_sessionfinish hook -- pytest's own hook signature
exitstatus
no_gpu  # tests/feature_selection/fe/gpu/test_exhaustive_device_independent.py -- monkeypatches GPU-absence
warmed  # tests/feature_selection/test_prewarm.py -- module-scoped prewarm fixture, asserted on via its side effects
reset_enabled  # tests/reporting/test_crash_reporting.py -- resets faulthandler state before/after each test
no_cache  # tests/training/composite/kernels_identity/test_ktc_dispatch_fallback.py -- disables KTC caching for the test
monotonic_lru_clock  # tests/training/test_cache_lru_eviction.py -- patches time.monotonic for deterministic eviction order
fake_phase_timer  # tests/training/test_phases_registry.py -- patches the phase-timing clock
patched_pysr  # tests/training/test_fe_pysr_seed.py -- monkeypatches the vendored pysr module
recwarn  # tests/training/test_hf_provider.py -- pytest's built-in warnings-recorder fixture
sample_categorical_classification_data  # tests/training/test_session_fixture_immutability_extended_sensor.py -- session-scoped fixture immutability probe

# --- Monkeypatch/mock/stub function params kept only to match the real function's calling signature (same class as scripts/vulture_whitelist.py's
# "Framework-mandated / documented-no-op parameter names" section, scoped to tests/). ---
constants  # test_core_infra_a_fixes.py fake_cv_func(**constants) -- CV callable signature
init_model  # test_evaluation_fixes.py fake CatBoost fit() -- sklearn/CatBoost fit() signature parity
window_index_name  # test_coverage_fill.py -- apply_fcn callback signature parity
create_features_names
max_bins  # test_mdl_binning_split_kernel.py _mdl_bin_edges_ref -- reference impl matches the real kernel's signature
rss_delta_mb  # test_biz_value_param_oracle.py quality_objective callback signature
segment_min_agreement  # test_monotonic_stability_batched_spearman_equivalence.py -- real function's kwarg-only signature
bytes_needed  # discretization vram-guard tests -- monkeypatched fe_gpu_has_vram_cushion(bytes_needed) signature
stack_arr  # test_orthogonal_scorer_bugfixes.py _fake_coefs -- real scorer callback signature
pre_transform  # test_fe_numeric_hygiene_guards.py _fake_eval -- EngineeredRecipe.eval signature parity
preprocess_params
assume_finite  # test_fe_pairs_failed_transform_no_stale_buffer.py _stub_discretize_2d_quantile_batch -- real kernel signature
required_bytes  # test_batch_pair_mi_gpu_vram_guard.py -- monkeypatched _gpu_upload_fits(required_bytes) signature
with_extremes  # test_gpu_resident_fe.py old_path -- real _radix_select_interior_edges signature parity
package  # test_kernel_tuning_cli_force.py / test_gen_default_tuning.py -- discover_fn(package=...) signature parity
N_CHAR_MAX  # test_mrmr_sklearn_joblib_compat_audit.py -- sklearn BaseEstimator.__repr__ signature parity
resolved_via_apply  # test_mrmr_append_engineered_no_repeated_assign.py _make_recipes -- recipe constructor kwarg
n_cands  # test_audit_cache_locks.py _fake_uncached -- real gate-computation signature parity
edge_cap  # test_shap_proxy_cluster.py _mock_gpu -- real GPU-dense kernel signature parity
art  # test_wide_data_scalability.py _run_shap stub -- real _run_shap(..., art) signature parity
input_features  # get_feature_names_out(input_features=None) -- sklearn transformer API signature parity
y_round  # test_biz_val_zero_importance_pruning.py _importance_fn -- real importance-fn callback signature
current_features  # test_rfecv_stability_swap_ci_regressions.py _fake_get_fi -- real FI-getter signature parity
importance_getter
reference_data  # test_helpers_importance_except_branch.py non_numeric_getter -- real getter signature parity
data_  # test_helpers_newaxes_fixes.py _spy -- real permutation-importance callable signature parity
target_
durable  # _save_threads_zero test helpers -- io.save_mlframe_model's real signature (bypasses a Windows zstd quirk)
auto_open  # test_plotly_kaleido_module_split_inv57.py write_html stub -- plotly's real write_html signature
include_plotlyjs
base1_scale  # test_composite_discovery_per_group.py _block -- synthetic-data builder kwarg
base2_scale
censor_frac  # test_composite_survival.py _make_aft -- synthetic AFT-data builder kwarg
revision  # test_training_feature_handling_fixes.py _fake_from_pretrained -- HF from_pretrained() signature parity
trust_remote_code
logical  # test_mrmr_kwargs_defaults_merge.py -- monkeypatched psutil.cpu_count(logical=...) signature
scale_y  # test_input_normalization_strategies.py _base_params -- config-builder kwarg
cuda_available  # test_mlp_runtime_defaults.py -- monkeypatched _probe_available_memory_bytes(cuda_available=...) signature
expected_self_destruct  # test_pipeline_output_preserves_pandas.py -- pytest.mark.parametrize id-pairing, consumed via the param tuple
kept_specs  # test_tiny_rerank_escape.py _make_self_stub -- self-stub constructor kwarg
timestamp_col  # test_temporal_audit_polars_fastpath.py _fake_audit -- real audit-fn signature parity
predict_params  # predict(self, X, **predict_params) -- sklearn predict() signature parity across TTR/quantile test doubles
dataloaders  # test_critical_fixes_critical.py predict stub -- PyTorch Lightning Trainer.predict() signature parity
model_out  # test_feature_handling_high_feature_handling.py _pool -- HF pooling-callback signature parity
encode_categoricals  # test_pysr_column_names_collision_free.py / test_pysr_y_train_wiring.py fake_run_pysr -- real run_pysr signature parity
train_texts  # test_provider_registry.py fit(self, train_texts) -- provider Protocol signature parity
evals_log  # test_trainer.py after_iteration -- LightGBM/CatBoost callback signature parity
ntree_end  # test_cb_iteration_metrics_target_type.py _RankerModel/_ClassifierModel stubs -- CatBoost predict/predict_proba(pool, ntree_end) signature parity
tokenizer  # test_fairness_computation.py _fake_scorer -- naive_*_score(model, tokenizer, sentence) real scorer signature parity
y_i8  # test_split_njit_fallback_logs.py _boom -- real _iterative_stratification_njit(y_i8, r, seed_int) signature parity
seed_int

# --- unsatisfiable-condition findings: intentionally unreachable branches, each with its own inline rationale at the call site (kept as `_NEVER_TRUE`-gated dead
# code, not deleted, per the comment at each site -- vulture has no per-line suppression, so the branch guard itself was changed from a literal `if False` to a
# module-level name so vulture's constant-folding no longer flags it; this whitelist entry documents that decision, not a silenced name). ---

# --- tests/feature_selection/conftest.py: IS_FAST_MODE is a documented re-export (see the
# comment directly above its import) so subdir tests can keep importing it from this conftest. ---
IS_FAST_MODE

# --- tests/reporting/test_every_writer_honours_format_subfolders.py: ``subfolders_on`` is a pytest fixture,
# requested by name in each test signature. vulture sees the parameter as an unused local. ---
subfolders_on

# --- tests/feature_selection/filters/test_fe_gpu_vram_cushion_no_reprobe.py: ``without_cupy`` is a pytest
# fixture, requested by name in each test signature. vulture sees the parameter as an unused local. ---
without_cupy

# --- tests/feature_selection/test_addone_pvalue_knob_reaches_every_site.py: ``plain_rate`` and ``add_one``
# are pytest fixtures, requested by name in each test signature. vulture sees an unused parameter. ---
plain_rate
add_one

# --- tests/training/neural/test_triton_bootstrap_reprobes_after_a_transient_fault.py: ``on_windows`` is a
# pytest fixture, requested by name in each test signature. ---
on_windows

# --- tests/feature_selection/regression/test_regression_mrmr_audit_2026_07_22.py: the monkeypatched lambda stands in for ``auto_detect_group_cols(X, max_cols,
# caller)`` and must keep that signature, so both parameters exist to be accepted and ignored. ---
max_cols
caller

# --- tests/models/test_per_member_backend_cache_key.py: ``_flaky`` stands in for the real tuning-cache
# lookup and must accept its full argument list; only ``calls`` matters to the assertion. ---
elements_per_member
autotune

# --- tests/training/composite/discovery/test_gate_evaluation_errors_reject.py: ``raising_inverse`` is a
# pytest fixture, requested by name in each test signature. vulture sees the parameter as an unused local. ---
raising_inverse

# --- tests/training/composite/discovery/test_bootstrap_mi_y_replicates_shared.py: ``unshared`` stands in for
# ``_bootstrap_gain_replicates`` and must accept its full keyword signature to be swapped in via monkeypatch. ---
mi_y_reps

# --- tests/training/composite/estimator/test_wrap_watchdog_oracle.py and test_regression_watchdog_yscale_object_target.py: the monkeypatched predict lambda
# stands in for the real wrapper.predict(X, inner_X=None) and must accept its full signature. ---
inner_X

# --- tests/training/composite/screening/test_lgb_shared_fold_construct_is_serialised.py and test_masked_fold_lgb_is_locked_and_identical.py:
# ``_ConcurrencyProbe``/the fake train callable stand in for ``lightgbm.Dataset``/``lightgbm.train`` and must accept their full constructor/call signature. ---
free_raw_data
num_boost_round

# --- tests/training/test_gpu_contention_cpu_fallback.py: the monkeypatched lambda stands in for
# ``compute_total_gpus_ram(gpus)`` and must accept its signature; only the return value matters here. ---
gpus

# --- tests/training/core/test_target_loop_group_major.py: ``train_one`` stands in for the real per-target
# training callable and must accept its full positional signature. ---
targets_

# tests/metrics/classification/test_classification_extras.py: fixture requested only for its host-quietness check.
quiet_host_for_ks_timing

# tests/test_meta/test_broad_except_logging_benchmarks_harness.py, tests/training/test_audit_stable_sort_cluster_followup.py,
# tests/training/test_default_via_or_trap.py: stand-in callables that must accept the real callee's signature.
member_sel
X_drop
seed_indices
models_and_predictions

# --- monkeypatch replacement-function / stub parameters kept to match the replaced signature (2026-10-17 CI vulture run). ---
max_devices  # tests/feature_selection/filters/test_mi_path_chooser.py
sigma0  # tests/feature_selection/regression/test_mrmr_core.py (CMA-ES stub __init__)
solutions  # tests/feature_selection/regression/test_mrmr_core.py (CMA-ES stub tell)
n_pool  # tests/feature_selection/regression/test_mrmr_fe_orthogonal.py
url  # tests/scripts/test_ci_version_matrix.py (urlopen stub)

# --- autouse-style fixtures requested by name for their side effect; the test body does not read them (vulture 100% false positive). ---
host_only  # tests/feature_selection/mrmr/core/test_prescan_block_pairs.py
cap_enabled  # tests/training/test_hgb_thread_cap.py
prune_only  # tests/feature_selection/regression/test_regression_pgn_cap_selected_vars.py (stand-in residual-rescue signature)

# --- 2026-11-06 CI sweep (vulture 2.16, lint-blocking): fixture side effects and stub signature parity. ---
_reset_module_state  # tests/conftest.py -- autouse fixture imported for its setup/teardown side effect
batch_rows  # tests/feature_engineering/transformer/test_gpu_memory_released_on_failure.py -- rff_matmul_cupy stub signature parity
async_sweep  # tests/inference/test_logical_constraints_ktc_key_includes_rule_count.py -- fake get_or_tune signature parity
euid  # tests/utils/test_private_temp_dir.py -- _is_private monkeypatch signature parity
base_f64  # tests/feature_selection/filters/test_usability_pair_candidates_bounded.py -- ranking-step spy signature parity
max_pairs  # tests/feature_selection/filters/test_usability_pair_candidates_bounded.py -- ranking-step spy signature parity
rank_pairs_by_joint_mi  # tests/feature_selection/filters/test_usability_pair_candidates_bounded.py -- ranking-step spy signature parity

# --- unused parameters of monkeypatch/mock replacement functions, kept to match the real signature (2026-11-30 CI vulture run). ---
X_fold  # tests/feature_selection/filters/test_stability_vote_host_replay_pool_share.py:17
child_x  # tests/feature_selection/filters/test_prefer_engineered_substitution_ceiling.py:16
cuda_ok  # tests/training/test_cluster28_mem_probe_fallback_not_cached_as_gpu.py:13
epsilon  # tests/feature_selection/wrappers/test_helpers_audit52_split_and_step.py:37
include_ineligible  # tests/feature_selection/test_cluster12_phase0_unknown_arm.py:11
is_f32  # tests/feature_selection/gpu/test_slow_fallbacks_are_logged_c20.py:97
max_bases  # tests/feature_selection/fe/test_target_mix_provenance.py:60
max_input_n  # tests/feature_selection/filters/test_ksg_lnc_seed_intens_and_gpu_jitter.py:17
max_length  # tests/training/test_cluster39_hf_nan_text_is_empty.py:18
max_workers  # tests/feature_selection/filters/test_audit26_modular_missingness_neural.py:31
min_relative_gain  # tests/feature_selection/fe/test_target_mix_provenance.py:60
min_seg  # tests/feature_selection/filters/test_hinge_gpu_fallbacks_log.py:100
n_calibration_per_rho  # tests/feature_selection/filters/test_audit26_modular_missingness_neural.py:142
no_device  # tests/feature_selection/fe/test_stage_concurrency_failed_stage_keeps_earlier_state.py:43 (+2 more)
override_existing  # tests/training/core/test_cluster37_knob_overrides_no_caller_mutation.py:21
raw_  # tests/feature_selection/fe/test_binned_numeric_agg_audit_fixes.py:47
return_std  # tests/training/test_cluster27_weighted_fi_skips_cuda.py:29
shared_mem_bytes  # tests/feature_selection/gpu/test_joint_hist_sweep_times_skewed_and_uniform.py:19
sidecar_oldest  # tests/utils/test_cluster29_disk_cache_protect_names.py:43 (+1 more)
small_pool_allowed  # tests/feature_selection/filters/test_pair_floor_scaled.py:46 (+7 more)
tile_rows  # tests/feature_selection/discretization/test_categorize_dataset_no_nan_mask.py:30
y_test_test  # tests/evaluation/test_oracle_drift_bootstrap_decorrelator_data_fixes.py:199
span_correction  # tests/feature_engineering/test_feature_engineering_edge_semantics.py:72
cf_base  # tests/feature_selection/mrmr/test_fe_stage_cascade_family_stages.py:54 (+1 more)
cf_va  # tests/feature_selection/mrmr/test_fe_stage_cascade_family_stages.py:54
autoreset  # tests/test_colorama_init_patch_covers_package_binding.py:15
is_partial_fit  # tests/training/test_pipeline_composite_fe_p2_fixes.py:97
z_joint  # tests/feature_selection/fe/gates/test_three_gate_batched_cmi_splits_on_out_of_memory.py:23 (mock replacement parameter kept for the real signature)

# --- 2026-12-14: replacement-function params matching the real signature, and a side-effect fixture. ---
lookup_only  # test_auto_scorer_shared_device_block.py, test_column_scan_resident_goes_to_device.py -- frame_columns signature
apply_fn  # test_replay_memo_shared_host_copies.py -- device_replay signature
exact_above  # test_orthogonal_pair_filter_vectorised.py -- cached_dense_finite_corr_matrix signature
passes_prevalence  # test_pairs_main_loop_arrays_equivalence.py -- patched method signature
passes_maxt
mem_size  # test_oof_warp_device_scan.py -- cupy memory hook malloc_postprocess signature
mem_ptr
pmem_id
omp_loads  # test_numba_layer_pinned_before_pynndescent.py -- skip-if-omp-cannot-load fixture
clean_gc  # tests/feature_selection/mrmr/test_fit_gc_scope.py -- fixture that restores the GC freeze/threshold state around each test
elements  # tests/feature_selection/fe/test_quantile_codes_gpu.py -- lambda replacing use_device_quantile_codes, signature only
sub_preds  # tests/test_raw_power_sum_variance_sites.py -- scripted stand-in for the fit solver, signature only
n_restarts
