"""A module-level function with no production call site enforces nothing.

A guard, a validator, a cleanup hook that nothing calls looks exactly like one that does: it is defined, it is tested, it appears in review. The only difference
is that whatever it enforces is not enforced, and that difference shows up as the bug it was written to prevent rather than as anything pointing here. A test
calling it is not a production call site, and neither is an `__all__` entry or a doctest -- that is how this class of dead control hides.

Baselined rather than gated: this repo has a large existing set, and the number that matters is whether a NEW one appears. The baseline can only shrink -- an
entry that gains a caller is drained on the next refresh.

`ignore` takes bare names for the shapes this check cannot judge and must not guess at: entry points
the interpreter or a framework calls, and the lazy-module protocol.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates
from tests.test_meta._repo_files import repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).resolve().parent / "_uncalled_functions_baseline.json"

#: Called by the interpreter, a framework or the import system rather than by name.
#: `__getattr__`/`__dir__` are PEP 562 lazy-module hooks; `main` is a console entry point;
#: `upgrade`/`downgrade` are alembic's.
_INTERPRETER_INVOKED = {"__getattr__", "__dir__", "main", "upgrade", "downgrade", "_popcount64_overload"}  # the last one: numba calls it through @overload

#: Earlier CPU kernel versions of the sufficient-summary pair check, kept on purpose: the measured predecessors of `_pair_mi_block_cpu` stay in the module so a later sweep or a regression
#: bisect can run them (see the profile record `audits/2026-10-22/profiles/_fe_sufficient_summary_pairs.md`).
_KEPT_KERNEL_VERSIONS = {
    "_pair_mi_best_per_first",
    "_pair_mi_best_per_first_v1",
    "_sorted_block_packed",  # the bootstrap walk's sorted block without the per-column tie counts; superseded by _sorted_block_counted, kept as its reference
    "fused_extval_candidates",  # the external-value candidate kernel over a stacked (n_ext, n) copy; superseded by the address-table kernels, which tests compare against it
    "fused_extval_candidates_tiled",  # the row-tiled address-table variant (10.9 ms against 7.3 for the staged default at 100000 x 125 x 6); rejected, kept not default
    # the column-at-a-time tile kernels of _fast_host_ops, superseded by their row-inner versions (100000 x 168 of a 4000-column float32 matrix: 41.6 ms -> 13.5 ms); the tests compare the new ones against them
    "_gather_rows_of_columns_njit",
    "_scatter_columns_to_rows_njit",
    "_tiled_transpose_njit",
    "_tiled_transpose_rows_njit",
    # the honest null's per-column host kernels, superseded by the tiled fallback codes and the column-grouped redo (0.2 -> 0.09 s and 1.02 -> 0.56 s per block); kept as their references
    "_fallback_codes",
    "_redo_accepted",
}

#: Documented public API: users call these, nothing inside the package has to. Each is exported (``__all__`` or a package
#: re-export) and covered by tests of its own.
_PUBLIC_API = {
    "fit_sentinel_map",  # the fit step of the train/serve-safe sentinel path (feature_engineering.sentinel_missing_count __all__): a caller fits it once on train and passes the map as per_column_sentinels; the add_* function names it in its docs and warning
    "apply_group_zero_sum_constraint",  # public prediction post-processing (calibration and inference twins); a caller applies it to its own predictions
    "edges_uniform",  # fixed-nbins uniform-width edges: the single-rule entry of the adaptive-nbins module next to edges_quantile (module __all__; test_discretization_coverage)
    "soft_winsorize",  # public estimators.custom utility (documented example); clip_to_quantiles uses its per-side helpers directly
    "ewma",
    "trimmed_mean",
    "overlap",
    "mrr",  # core / metrics utilities
    "feature_matrix",
    "to_polars",
    "indicator",
    "inject_matched_probes",
    "probe_false_discovery_rate",  # mlframe.data
    "replay_report",
    "spec_hash_for",
    "assert_oracle_agrees_with_dit",
    "reference_crosscheck",  # benchmark-bed tooling
    "create_aggregated_features",
    "optimize_pipeline_by_gridsearch",
    "get_full_classifier_name",
    "predict_mlframe_models_suite",
    "serving_base_from_columns",
    "blend",  # blend is exported as pseudo_bma_blend
    "bootstrap_metric_clustered",  # single-metric form, re-exported from mlframe.evaluation.bootstrap
    "track_package",  # extension hook: a downstream package opts its numba kernels into the dependency-aware cache stamp
    "uninstall_log_sanitizer",  # inverse of install_log_sanitizer: puts the previous logging record factory back; pinned by tests/utils/test_log_sanitize.py
    "create_mlflow_run_label",
    "get_or_create_mlflow_run",
    "embed_website_to_mlflow",  # user-facing helpers of mlframe.integrations.mlflow, each pinned by tests/integrations/test_mlflow.py
    "clip_to_quantiles_hard",  # documented preset for choosing a target transform (1%/99% quantile clip)
    "clip_to_quantiles_winsor_quantile",  # documented preset for choosing a target transform (soft winsorise)
    "reset_openmp_smoke",  # compatibility alias for the old hnswlib API; a no-op kept so old imports keep working
    "operand_uplift_null_bar",  # exported through the module's __all__ (feature_engineering_pairs operand floor); public surface
    "set_dtw_dispatch_threshold",  # documented tuning knob for the DTW GPU/CPU crossover; a user sets it
    "get_metric_direction",  # public accessor for a metric's registered direction
    "list_registered",  # public introspection of the metric registry
    # public function of mlframe.feature_selection.filters.hermite_fe (no __all__ there by design), covered by test_plugin_mi_classif_dispatch.py
    "plugin_mi_classif_batch_fast",
    # public deep-import helper of mlframe.feature_selection.importance (the module pulls matplotlib, so it is not re-exported), covered by
    # test_importance.py
    "compute_permutation_importances",
    # public deep-import helper of mlframe.feature_selection.optbinning (optional optbinning dependency), covered by test_optbinning.py
    "get_binningprocess_featureselectors",
    # public DTW backend chooser; mlframe.signal re-exports only stdlib signal (name-shadow guard), so the surface is mlframe.signal.dtw, covered by
    # tests/signal_tests/test_dtw.py
    "dtw_dispatch",
    # exported through the decision_curve module __all__ and the charts package re-export: the net-benefit curve and the row count it scores, covered by test_charts_decision_curve.py
    "compute_net_benefit",
    "effective_binary_n",
}

#: Re-exported from a package ``__init__`` (``from x import f`` or ``__all__``): the package's public surface for library
#: users, so no production call site is expected. Classified as public API; new names must be added here with the export.
_REEXPORTED_PUBLIC_API = {
    "apply_group_zero_sum_constraint",  # the per-group zero-sum correction of the calibration and inference packages (each package __init__ exports its own); the multi-constraint form is what the suite calls, the single constraint is the documented entry for known conservation-law targets (test_biz_val_group_zero_sum_constraint)
    "entropy_chao_shen",  # Chao-Shen entropy of a normalised frequency vector, in the info_theory __all__ next to mi_chao_shen; its parity with the shared chao_shen_entropy_from_counts is pinned in test_chao_shen_duplicates_agree
    "evaluate_candidates",  # the thread-worker entry of the candidate scorer, public name of the filters package (_legacy.__all__, mrmr/__init__); the screen scores serially now, the entry stays for callers that run it on their own threads
    "sanitize",  # the dict / list copier, public name of the filters package (_legacy.__all__, mrmr/__init__); the per-worker copies of the retired scoring pool were its only internal use
    "get_fleuret_criteria_confidence_parallel",  # the segmented Fleuret confirmation (the former joblib route, now sequential segments), public name of the filters package (_legacy, mrmr/__init__) and the reference of the worker-count tests
    "get_stage1_survivors",  # listed in the _shap_proxy_prefilter module __all__: public accessor for the stage-1 survivor mask
    "train_postcalibrators",  # re-exported by the calibration.post facade (from ._post_train_calibrators import ...)
    "_baseline_inputs_hash",
    "_detect_fourier_freq_for_col",
    "_ewma_compute_batched",
    "_frac_diff_inverse_compute_batched",
    "_knuth_log_posterior",
    "_ksg_mi_1d",
    "_polars_df_has_null_in_categorical",
    "_pre_pipeline_cache_clear",
    "_quantile_edges_2d_njit_partition",
    "_residualise",
    "_resolve_model_spec",
    "acquire_provider",
    "add_anchor_extrapolation_features",
    "add_fast_rolling_stats",
    "add_ohlcv_ratios_rlags",
    "add_ohlcv_ta_indicators",
    "add_sentinel_missing_count_feature",
    "additive_interaction_diagnostic",
    "adversarial_stochastic_blend",
    "adversarial_validation_feature_audit",
    "anchor_density_features",
    "anchor_ewm_features",
    "anchor_quadratic_extrapolation_features",
    "anchor_residual_rmse_features",
    "apply_calendar_anomaly_flag",
    "apply_cat_cooccurrence_svd",
    "apply_group_bias_correction",
    "apply_group_zero_sum_constraint_multi",
    "apply_logical_constraints",
    "apply_prediction_band_correction",
    "assembled_column_names",
    "assert_estimators_disjoint",
    "auc_ci",
    "audit_target_over_time",
    "auto_aware_gate",
    "backtest_override",
    "bayesian_alpha_fit",
    "bayesian_alpha_fit_bootstrap",
    "benchmark_polyeval_cpu_backends",
    "binned_unique_count",
    "boolean_pair_interactions",
    "borda_fuse",
    "build_meta_stack_ensemble",
    "build_panel_sequence_tensor",
    "cascade_select_stable",
    "cat_cooccurrence_svd_with_recipes",
    "cb_native_only",
    "check_cpu_flag",
    "check_pairwise_score_correlation",
    "clear_numeric_code_cache",
    "cmi_or_csu",
    "cohen_kappa_binary",
    "collapse_predictions_by_group",
    "collect_and_score",
    "compare_selectors",
    "compose_fuzzy_membership_figure",
    "compose_spectral_embedding_figure",
    "composite_model_card",
    "composite_report",
    "compute_auxiliary_feature_prediction_features",
    "compute_numaggs_parallel",
    "compute_row_level_then_average_predictions",
    "compute_test_likeness",
    "config_from_dict",
    "control_difference_augment",
    "create_experiment",
    "create_ohlcv_wholemarket_features",
    "create_redundant_continuous_factor",
    "create_windowed_features",
    "cross_validate_asymmetric_rescale",
    "cumulative_gains_curve",
    "custom_collate_fn",
    "cusum_features",
    "data_banzhaf",
    "delong_test",
    "describe_available_panels",
    "detect_correlated_label_groups",
    "detect_expanding_window_feature_leakage",
    "detect_pair_symmetry",
    "detect_sentinel_values",
    "dfa_alpha2_quadratic",
    "diagnose_error_accumulation",
    "discover_and_wrap",
    "discover_and_wrap_classification",
    "discover_logical_constraints",
    "discover_structure",
    "discretize_sklearn",
    "distribution_matching_subset_search",
    "dro_reweight_fit",
    "drop_noninformative_vs_reference",
    "drop_raw_after_embedding",
    "dual_optimizer_weight_blend",
    "embedding_only",
    "enrich_ensemble_preds_with_numaggs",
    "ensemble_probabilistic_predictions_streaming",
    "entity_diff_features",
    "entity_inter_event_features",
    "evaluate_model",
    "ewma_multi_alpha_features",
    "ewma_residual",
    "export_serving_spec",
    "extract_sequences_chunked",
    "f_beta_score",
    "fast_adjusted_r2_score",
    "fast_cv_rmse",
    "fast_epsilon_band_accuracy",
    "fast_explained_variance",
    "fast_mape_mean",
    "fast_mase",
    "fast_mean_bias_error",
    "fast_mrae",
    "fast_multiclass_confusion_metrics_block",
    "fast_nash_sutcliffe",
    "fast_pearson_corr",
    "fast_percent_better",
    "fast_regression_metrics_block",
    "fast_rel_mae",
    "fast_smape",
    "fast_tweedie_deviance",
    "fast_wmape",
    "find_change_points",
    "fit_group_bias_correction",
    "fit_operand_prewarp",
    "fit_with_unlabeled",
    "flag_subgroup_only_feature_overfit_risk",
    "flatten_masked_multilabel",
    "format_unified_target_verdict_table",
    "frac_diff",
    "friedman_h_statistic",
    "fuzzy_entity_group_features",
    "fuzzy_partition_encode",
    "g_mean_binary",
    "gains_table",
    "general_acf",
    "generate_modelling_data",
    "generate_pareto_artifact",
    "geometric_weight_blend",
    "get_experiment_routes",
    "get_experiments",
    "get_handler_spec_for_axis",
    "get_render_failure_stats",
    "get_sapp_dataset",
    "get_simple_stats_names",
    "gini_from_auc",
    "gmm_bic_membership_features",
    "graph_neighbor_aggregate",
    "graph_spectral_feature_names",
    "graph_spectral_features",
    "graph_structural_features",
    "greedy_backward_ensemble_elimination",
    "group_causal_attention_mask",
    "heterogeneous_relevance_vote",
    "hgb_max_features_cap",
    "hill_climb_ensemble",
    "holiday_calendar_features",
    "holiday_name_target_encode_cross_locale",
    "imputation_sensitivity_check",
    "interval_quality_summary",
    "inverse_distance_weighted_aggregate",
    "is_catboost_model",
    "is_linear_model",
    "is_within_noise_band",
    "kalman_filter_posterior_1d",
    "kalman_smoother_posterior_1d",
    "knn_aggregate",
    "knn_gradient_features",
    "knn_graph_edges",
    "knn_label_dispersion_features",
    "knn_shapley_multi_target_regression",
    "knn_shapley_multilabel",
    "knn_within_bucket_aggregate",
    "knockoff_importance",
    "last_k_distinct_states_with_durations",
    "latent_parameter_recovery_features",
    "lift_curve",
    "link_prediction_features",
    "list_transforms",
    "load_mlframe_suite",
    "load_serving_spec",
    "local_density_features",
    "local_linear_detrend",
    "lock_differences",
    "magnitude_sample_weight",
    "make_composite_regressor",
    "make_per_column_specs",
    "make_purged_cv",
    "masked_multilabel_logloss_objective",
    "melt_to_long_gbm_features",
    "merge_perticker_and_wholemarket_features",
    "mi_or_su",
    "mi_or_su_from_classes",
    "model_card_verdict",
    "monotonic_deviation_stability_filter",
    "multi_decomposition_feature_bank",
    "multi_scale_hurst",
    "multi_window_aggregate",
    "multifractal_dfa",
    "nadaraya_watson_smooth",
    "native_xgboost_gpu_shap_contribs",
    "nested_ma_decompose",
    "nested_ma_decompose_chain",
    "null_importance_filter",
    "odds_ratio_combine",
    "optimal_ordinal_cutpoints",
    "optimise_pair_multimode",
    "optimize_composite",
    "optimize_group_blend_weight",
    "optimize_persistence_floor",
    "overfit_verdict",
    "pair_vi",
    "particle_filter_posterior",
    "per_fold_majority_accept",
    "per_group_behavioral_stability",
    "per_group_cum_reduce",
    "per_group_nadaraya_watson_smooth",
    "per_group_nth",
    "per_group_recency_weighted_mean",
    "per_group_recency_weighted_mode",
    "per_group_rolling_reduce",
    "plugin_mi_classif_dispatch",
    "plugin_mi_classif_fast",
    "polars_dynamic_window_aggregate",
    "positions_within_group",
    "postprocess_candidates",
    "predict_quantile_ensemble",
    "predicted_group_aggregate_feature",
    "predictions_time_instability",
    "predictor_consensus_entropy",
    "predictor_consensus_trimmed_stats",
    "predictor_disagreement_features",
    "predictor_max_pairwise_distance",
    "predictor_outlier_signature",
    "predictor_quantile_spread",
    "predictor_top2_mode_gap",
    "predictor_weighted_consensus",
    "prewarm",
    "prewarm_fs_cupy_kernels",
    "process_nans",
    "process_nulls",
    "provider_status",
    "pseudo_bma_weights",
    "quantile_normalize_per_group",
    "radius_aggregate",
    "randomize_as_of_lag",
    "rank_percentile_transform",
    "rank_subgroup_feature_overfit_risk",
    "ranked_probability_score",
    "read_experiment",
    "read_glove_embeddings",
    "read_route",
    "recency_weighted_rolling_mean",
    "recency_weighted_rolling_std",
    "recommend_transform_candidates",
    "regime_headroom_map",
    "register_model_axis_support",
    "remediate_drifting_features",
    "render_regime_headroom_map",
    "reset_capability_cache",
    "reset_render_failure_stats",
    "residency_audit",
    "rff_apply_state",
    "ridge_coefficient_prefilter",
    "rolling_dfa_alpha",
    "rolling_dominant_freq_idx",
    "rolling_extrema_density",
    "rolling_hf_lf_ratio",
    "rolling_higuchi_fd",
    "rolling_hurst",
    "rolling_integral_above_baseline",
    "rolling_longest_monotone_run",
    "rolling_mean_abs_d2",
    "rolling_n_peaks",
    "rolling_n_troughs",
    "rolling_periodicity_score",
    "rolling_quantile_spread",
    "rolling_shannon_entropy_binned",
    "rolling_spectral_bandwidth",
    "rolling_spectral_centroid",
    "rolling_spectral_entropy",
    "rolling_spectral_flatness",
    "rolling_spectral_flux",
    "rolling_spectral_rolloff",
    "rolling_target_correlation_tracker",
    "rolling_total_variation",
    "rolling_zero_crossings",
    "route_spec_column_by_group",
    "row_wise_extremality_index",
    "rows_until_next_anchor",
    "rrf_ensemble",
    "rrf_fuse",
    "run_efs",
    "run_grid",
    "run_pysr_fe",
    "safely_compute_mps",
    "scan_temporal_leak",
    "seed_averaged_fold_scores",
    "select_features_fdr",
    "select_features_noise_floor",
    "sequence2vec_entity_features",
    "shapley_blend",
    "shared_attribute_edges",
    "should_promote",
    "show_mps_regions",
    "showcase_pycaret_datasets",
    "sort_df_by_time_column",
    "specificity_npv_fpr_fnr",
    "spiegelhalter_z",
    "stability_select_specs",
    "stack_relational_features",
    "stochastic_bandit_selection",
    "stochastic_bandit_selection_ensemble",
    "stream_key",
    "support_mask_from_selector",
    "tfidf_only",
    "tfidf_svd_entity_embedding",
    "tmc_shapley",
    "top_k_accuracy",
    "train_automl_models_suite",
    "training_sample_weight_from_valuation",
    "unanimous_permutation_prune",
    "update_routes_audiences",
    "use_dcd",
    "use_group_mi",
    "variance_gated_pairwise_diff",
    "varying_size_top_k_subsets",
    "wait_prewarm",
    "windowed_edge_aggregate_diff",
    "winkler_score_per_group",
    "winkler_score_per_row",
    # exported through the defining module's __all__ (triage 2026-10-16): public surface, no in-repo caller expected
    "_load_model_cache_clear",
    "_marginal_mm_mi",
    "_mark_kaleido_persistent_burned",
    "_optin_keep_frac",
    "adversarial_frame",
    "apply_lof_block",
    "apply_mahalanobis_density",
    "apply_random_fourier_block",
    "apply_sir_direction",
    "audit_target_maturity",
    "batch_mi_with_noise_gate_cupy_v1",
    "best_on_calibration_mi",
    "bin_smooth",
    "braun_blanquet",
    "bur_term",
    "cache_artefact",
    "categorical_series",
    "chao_shen_entropy",
    "chao_shen_mi",
    "clean_mlframe_model",
    "clear_cmi_xc_resident_cache",
    "cmim_score",
    "composite_group_agg_with_recipes",
    "compute_gp_smoothed_features",
    "compute_inverse_frequency_class_weights",
    "compute_simple_stats_numba_arr",
    "constant_series",
    "create_ts_features_parallel",
    "crps_from_quantiles",
    "cv_stability_check",
    "delta_weights",
    "detect_conditional_gate",
    "detect_integer_lattice",
    "detect_pairwise_modular",
    "detect_regime_changepoints",
    "detect_row_argmax",
    "dice",
    "discover_logical_constraints_soft",
    "dpmine_mi",
    "easy_ensemble_fit_predict",
    "edges_quantile",
    "ensure_composite_collinear_tuning",
    "ensure_composite_corr_tuning",
    "ensure_per_member_tuning",
    "fit_composite_similarity",
    "flatten_masked_multilabel_class_weights",
    "gap_fraction",
    "generate_cat_pair_crosses",
    "generate_cat_triple_crosses",
    "generate_market_price",
    "geometric_median",
    "get_ts_window_name",
    "grouped_agg_with_recipes",
    "high_card_text_column",
    "high_card_text_series",
    "hull_ma_deviation",
    "hull_moving_average_multi",
    "hybrid_orth_mi_elasticnet_fe_with_recipes",
    "hybrid_orth_mi_lasso_fe_with_recipes",
    "hybrid_orth_mi_meta_fe",
    "inf_heavy_float_series",
    "jmim_score",
    "joint_synergy_mi",
    "ksg_mi_dispatch",
    "kulczynski",
    "lgb_dataset_reuse_capable",
    "lof_scores",
    "log_methods",
    "mah_mi",
    "mahalanobis_density_feature",
    "map_at_k",
    "median_safe",
    "minde_mi",
    "ndcg_at_k",
    "ochiai",
    "ordinal_pattern_lexicographic_rank",
    "parse_diff_basis_col_name",
    "per_cell_stats_bincount",
    "plot_alpha_stability",
    "plot_interval_coverage",
    "plot_interval_width_vs_x",
    "plot_linear_fit",
    "plot_mi_gain_with_ci",
    "plot_per_family_disagreement",
    "plot_per_fold_tiny_rmse",
    "plot_predictions_vs_actual",
    "plot_qq",
    "plot_reliability_diagram",
    "post_calibrate_model",
    "prepare_df_for_xgboost",
    "prod_like_frame",
    "prod_like_frame_small",
    "proportions_significantly_different",
    "proximity_to_distance",
    "purged_oof_holdout",
    "quantile_safe",
    "quantile_summary",
    "random_fourier_features",
    "rank_subpopulation_drift_severity",
    "recency_step_weight",
    "reconstruct_pseudo_group_ids",
    "renyi_alpha_cmi",
    "required_n_for_proportion",
    "reset_cache",
    "rf_outlier_measure",
    "rf_proximity_matrix",
    "robust_mean_mestimator",
    "scan_conditional_gate",
    "scan_integer_lattice_pairs",
    "scan_row_argmax",
    "score_pair_mi",
    "select_best_iteration_by_aggregate_cv",
    "sequence2vec_transform_new_entities",
    "sir_direction_features",
    "sparse_null_series",
    "standalone_diagnostics",
    "to_pandas_or_array",
    "total_correlation",
    "triple_interaction_information",
    "tversky",
    "upper_tail_coefficient",
    "usable_text_features",
    "visualize_ml_metric_by_time",
    "wilson_interval",
    "winsorized_mean",
    "wrap_with_logging",
    "xgb_dmatrix_reuse_capable",
    "compute_mutual_info_regression",  # exported through the defining module __all__ (owner decision: export)
    "parse_routing_col_name",  # exported through the defining module __all__ (owner decision: export)
    "npnbArrayMinMax",  # re-exported by mlframe.core (its package namespace already exposes it)
    "topk_by_partition",  # re-exported by mlframe.core (its package namespace already exposes it)
    "arrayCountingArgSort",  # re-exported by mlframe.core (its package namespace already exposes it)
    "arrayCountingArgSortAndUniqueValues",  # re-exported by mlframe.core (its package namespace already exposes it)
    "arrayCountingSort",  # re-exported by mlframe.core (its package namespace already exposes it)
    "get_dist_percentage_span_for_sd",  # re-exported by mlframe.core (its package namespace already exposes it)
    "box_cox_plus_c",  # re-exported by mlframe.estimators (its package namespace already exposes it)
    "identity",  # re-exported by mlframe.estimators (its package namespace already exposes it)
    "inv_box_cox_plus_c",  # re-exported by mlframe.estimators (its package namespace already exposes it)
    "inv_log_plus_c",  # re-exported by mlframe.estimators (its package namespace already exposes it)
    "log_plus_c",  # re-exported by mlframe.estimators (its package namespace already exposes it)
    "qubed",  # re-exported by mlframe.estimators (its package namespace already exposes it)
    "evaluate_estimators",  # re-exported by mlframe.evaluation (its package namespace already exposes it)
    "plot_pr_curve",  # re-exported by mlframe.evaluation (its package namespace already exposes it)
    "categorize_1d_array",  # re-exported by mlframe.feature_selection.filters (its package namespace already exposes it)
    "compute_shap_on_cv",  # re-exported by mlframe.inference (its package namespace already exposes it)
    "get_models_raw_predictions",  # re-exported by mlframe.inference (its package namespace already exposes it)
    "read_trained_models",  # re-exported by mlframe.inference (its package namespace already exposes it)
    "fast_aucs_per_group",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "make_brier_precision_scorer",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "numba_warmup",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "js_divergence",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "kl_divergence",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "ks_distribution_distance",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "population_stability_index",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "wasserstein_1d",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "compute_batch_rmse",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "set_gpu_thresholds",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "fast_multilabel_classification_metrics_block",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "dcg_at_k",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "expected_reciprocal_rank",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "hit_at_k",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "precision_at_k",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "ProbaScoreProxy",  # re-exported by mlframe.metrics (its package namespace already exposes it)
    "optimize_finite_onedimensional_search_space",  # re-exported by mlframe.models (its package namespace already exposes it)
    "mc_dropout_predict",  # re-exported by mlframe.training (its package namespace already exposes it)
    "predictive_entropy",  # re-exported by mlframe.training (its package namespace already exposes it)
    "duan_log_smearing_factor",  # re-exported by mlframe.training (its package namespace already exposes it)
    "smearing_predict",  # re-exported by mlframe.training (its package namespace already exposes it)
    "tta_predict",  # re-exported by mlframe.training (its package namespace already exposes it)
    "tta_predict_spread",  # re-exported by mlframe.training (its package namespace already exposes it)
    "mean_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "plurality_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "borda_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "dowdall_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "copeland_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "condorcet_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "baldwin_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "minimax_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "optimality_gap_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "threshold_election",  # exported by mlframe.votenrank through its lazy export map (leaderboard._rules)
    "spearmanr_batched",  # exported by mlframe.metrics (direct-use public surface)
    "spearmanr_batched_dispatch",  # exported by mlframe.metrics (direct-use public surface)
    "set_spearmanr_dispatch_threshold",  # exported by mlframe.metrics (direct-use public surface)
    "bootstrap_auc_distribution_parallel",  # exported by mlframe.metrics (direct-use public surface)
    "composite_value_report",  # exported by mlframe.training.composite (__all__)
    "mondrian_ood_summary",  # exported by mlframe.training.composite (__all__)
    "concordance_index",  # exported by mlframe.training.composite (__all__)
    "check_and_rediscover",  # exported by mlframe.training.composite (__all__)
    "detect_cat_columns",  # exported by mlframe.training.composite (__all__)
    "ksg_mi_pair",  # exported by mlframe.feature_selection.filters (__all__)
    "ksg_mi_with_significance",  # exported by mlframe.feature_selection.filters (__all__)
    "nsb_mi",  # exported by mlframe.feature_selection.filters (__all__)
    "optimal_bin_edges",  # exported by mlframe.feature_selection.filters (__all__)
    "apply_bin_edges",  # exported by mlframe.feature_selection.filters (__all__)
    "compose_pair_fe",  # exported by mlframe.feature_selection.filters (__all__)
    "validate_pair_fe_cv",  # exported by mlframe.feature_selection.filters (__all__)
    "numpy_rng_scope",  # exported by its package (__all__ / lazy export map)
    "wavelet_denoise",  # exported by its package (__all__ / lazy export map)
    "benjamini_hochberg_reject",  # exported lazily through mlframe.training
    "list_registered_specs",  # exported lazily through mlframe.training
    "unregister_metric",  # exported lazily through mlframe.training
    "calibration_adjusted_score",  # exported lazily through mlframe.training
    "recalibration_rmse_gain",  # exported lazily through mlframe.training
    "rank_transforms_by_waic",  # exported lazily through mlframe.training
    "score_trivial_baselines",  # exported through mlframe.feature_selection.filters
    "select_usability_aware_features",  # exported through mlframe.feature_selection.filters
    "recover_composite_y_scale_metrics",  # exported lazily through mlframe.training
    "screen_base_pool",  # exported lazily through mlframe.training
    "attach_grouped_causal_bases",  # exported lazily through mlframe.training
    "make_pool",  # exported lazily through mlframe.training
    "make_dmatrix",  # exported lazily through mlframe.training
    "make_lgb_dataset",  # exported lazily through mlframe.training
    "compare_targets_performance",  # exported lazily through mlframe.training
}

#: Offline synthetic-data generators (calibration probability samplers): called by benchmarks and tests to build
#: controlled inputs, never by the shipped pipeline. The gate scans production files only, so a benchmark call would not
#: clear the entry; the reason is recorded here instead.
#: Cache-reset helpers that tests call to isolate a memoised availability probe (documented in each docstring).
_TEST_UTILITIES = {
    "set_store",  # replaces the process-wide stage-duration store (None builds it again); test_fe_planner_machines_and_durations uses it
    "load_selected_profile",  # activates the hypothesis profile named by the environment; tests/conftest.py calls it at collection
    "_reset_gpu_oom_cooldown",  # clears the shared GPU OOM cooldown circuit breaker between tests; 13 test modules call it (fe_gpu_vram.py)
    "clear_edge_memo",  # the public reset of the supervised-edge memo (in __all__); test_edge_memo_warmup isolates cases through it
    "wait_for_cold_check",  # the public join of the background cold-kernel-cache check (in __all__); test_kernel_tuning_ensure_and_policy waits on it
    "reset_catboost_available_cache",
    "reset_cublas_probe",  # tests re-probe a monkeypatched backend through it (its docstring says so)
    "invalidate_stale_numba_caches",  # the numba cache guard, called by the session fixture in tests/conftest.py (commit 664925a85)
    "reset_cluster_su_gpu_probe",
    "reset_gpu_model_available_cache",
    "is_numba_active",  # fast-path probe that tests assert on; not a production call site
    "clear_mah_y_binning_cache",  # test-isolation reset of the MAH binning cache
    "clear_shared_error_prep",  # test-isolation reset of the shared error-prep cache
    "_clear_gate_cache",  # test-isolation reset of the ensemble gate cache
    "reset_gpu_argsort_probe",  # test-isolation reset of the GPU argsort probe
    "reset_fe_family_wall",  # test-isolation reset of the FE family wall-clock accumulator
    "_reset_fe_gpu_pool_limit_flag",  # test-isolation reset of the GPU pool-limit flag
    "_reset_for_tests",  # test-isolation reset of the kernel-tuning state
    "_lib_versions_cache_clear",  # test-isolation reset of the library-version cache
    "cache_bytes",  # recorded-size readout for tests and diagnostics of the CatBoost pool budget
    "is_triton_available",  # Triton availability probe for callers and tests
    "reset_gpu_probe",  # test hook that re-probes GPU availability after monkeypatching
    "reset_cmi_forder_cache",  # test/free-memory reset of cached F-order copies
    "reset_gpu_metrics_probe",  # test hook that re-probes GPU availability for metrics
    "_is_windows",  # single chokepoint for OS detection, monkeypatched by tests
    "_ranknet_pair_cache_clear",  # test-only reset of the RankNet pair cache
    "set_default_cache",  # test hook that replaces the process-wide cache singleton
    "_discovery_cache_bytes_total",  # directory-walk ground truth the caching tests compare the incremental _total_bytes accumulator against
    # live-registry reader used by tests/training/composite/test_provenance_formula_coverage.py to check every transform has a formula and description
    "_registered_transform_names",
    "clear_dependency_memos",  # forgets the per-process numba-cache dependency digests; test_numba_cache_cross_file_invalidation calls it after editing a dependency file in place
}

#: Superseded implementations kept as runnable references (REJECTED is not DELETED): each was replaced by a faster or
#: differently-shaped production path, and its removed caller is recorded in the commit that swapped it. They stay as the
#: bit-identity oracle of the replacement's tests. Restoring a caller here would route production back to the old path.
_KEPT_SUPERSEDED_REFERENCES = {
    "root_decision_binary",  # the int8 reference of the packed root decision; test_packed_root_decision compares against it
    "root_decision_tie_free",  # the tie-free root reference; test_mdlp_root_precheck compares against it
    "gather_binary_stream",  # the sequential label gather of the binary root decision; kept as the reference of the packed path
    "pack_sorted_labels",  # the first packing; superseded by pack_sorted_labels_from_bits (test_packed_root_decision compares them)
    "oos_dedupe_njit",  # replaced by the presorted distinct-pair pass (commit 9d6a49ae6); kept for the parity test
    "oos_mdlp_cuts_njit",  # the unsorted OOS MDLP cut search; test_mdlp_oos_presorted compares it to the presorted variant
    "permuted_labels",  # replaced by the parallel batched generator (commit 493deb834); kept as the sequential reference
    "_top_marginal_mi_columns",  # removed from the FE sweep in commit 6eeec7029 (the sweep now covers every column); kept as a reference
    "_binagg_null_calibrated_floor",  # the single-block floor; production folds the per-permutation maxima of the column blocks itself (fmax over blocks); test_resident_mi_candidate_cache uses it
    "fit_logistic_ridge_newton_numpy",  # the NumPy twin the Newton kernel is tested against (test_gate_newton_kernel)
    "search_target_transform",  # the equal-width-MI proposer plus ridge gate, replaced by the Jacobian log-likelihood link search (_target_transform_ll); test_target_transform_search keeps it as the measured baseline
    "launch_k3",  # version 3 of the root-split kernel, bench-rejected (1.4 to 1.8 times slower than v2, see the module header); test_honest_null_k3 keeps the equivalence for a tuner
    "fits_shared",  # the shared-memory guard of version 3 (launch_k3); same status
    "get_kernel_k4f",  # version 4f of the root-split kernel, rejected (gain error 2.4e-6 against gains of 1e-4); test_honest_null_k4 keeps the equivalence
    "fe_column_blocks",  # the frame twin of ColumnArena.blocks (documented reading seam for frames larger than memory); test_fe_column_blocks pins it
    "masked_abs_spearman_many",  # version 1 of the batched masked Spearman; version 2 (presorted rows) is dispatched, test_eng_dedup_presorted_spearman compares them
    "_bspline_basis_values_numpy",  # the numpy twin kept as the test oracle of the compiled B-spline basis (test_bspline_basis_kernel)
    "_many_level_hists",  # the cupy chain of the many-level tied bootstrap counts, replaced by the fused kernel of _bootstrap_many_levels_gpu; test_bootstrap_many_levels_fused_identity pins the kernel to it
    "_order1_candidate_stats",  # the per-candidate order-1 floor stats, replaced by the flat one-pass build; test_order1_stats_flat_identity pins the flat form to it
}

#: Test-referenced kernels and oracles that have no production caller. Each one is compared by a named test, so deleting it would
#: lose the reference the test checks the production twin against; restoring a caller would route production to a variant that
#: was measured as slower, coarser or unsafe.
_KEPT_TEST_REFERENCES = {
    "clear_dependency_memos",  # drops the memoised dependency digests of the numba cache key; production never edits a source in place, tests/core/test_numba_cache_cross_file_invalidation.py does and calls it between edits
    "packed_f32_argsort_v1",  # the unfused cupy expression the fused packed argsort replaced; test_packed_f32_argsort_equals_argsort compares the two orders
    "ledger_rows",  # the row form of the lazy pair-rejection records; test_pair_rejection_lazy_row_equals_eager compares it with the eager rows
    "median_pair_njit",  # the host twin of the device median_pair kernel; tests/feature_selection/gpu/test_fourier_axis_fit_gpu.py checks the two middle ranks against it
    "heldout_moments_njit",  # the host twin of the device held-out moment sums; tests/feature_selection/gpu/test_heldout_gate_gpu.py compares the sums
    "precompute_heavy_tail_flags",  # the batched heavy-tail flags precompute; not connected to the fit yet (its own commit says so), test_heavy_tail_batch_flags pins its output
    "_hats",  # the dense hat basis of the pair sufficiency test; production builds the sparse twin (_hat_cells), test_pairs_sufficiency_sparse_bases compares the two element for element
    "_scan_freqs",  # the host scan grid of the Fourier refinement; production builds it on the device (_scan_freqs_dev), test_fourier_scan_freqs_device checks the values are equal
    "_argmax_freq",  # the host argmax of the Fourier power; production reads the device twin (_argmax_freq_dev), the same test compares them
    "_as_frame_and_names",  # the float-matrix + names form of the SHAP carrier; production reads the carrier through _carrier_and_names, and test_cluster21_shap_carrier_probes_a_prefix / test_charts_shap_panels check the float form against it
    "_chao_shen_entropy_from_counts",  # the Chao-Shen entropy of a count vector, the reference of the production coverage kernels (AUD23-22 compares values on one table)
    "entropy_chao_shen",  # the exported Chao-Shen entropy (info_theory __all__), the oracle of the coverage-corrected MI tests; production calls the fused kernels
    "_occupied_joint_k_cm_njit",  # the single-phase column-major distinct-code count, the reference of the two-phase kernel the host and device paths call (test_occupied_joint_k_twophase compares them)
    "_gaussian_kde_log",  # the single-bandwidth form of the log-KDE; the density-ratio features call the multi-bandwidth twin, and test_density_ratio_kde_gemm_identity and test_cluster09_kde_shared_distances check the twin against this form value for value
    "_su_codes_of_finite_columns",  # the per-column host form of the SU quantiser (int32 codes and a bin count each), the oracle the device twin and the tiled block writer are checked against (test_su_quantiser_device_twin)
    "corrected_joint_mi",  # the joint MI of a column list built from scratch, the oracle test_selection_compaction checks the prefix-cached JointCache against
    "_pairwise_occupied_joint_k_njit",  # the serial distinct-code count of the pair tables, the reference of the fast kernel (test_pair_occupied_joint_k_fast_kernel compares them)
    "_deviance",  # the numpy / cupy form of the logit likelihood-ratio statistic, the oracle the njit twin and the device kernel of the logit credit are checked against (test_unary_credit_logit_kernels)
    "_bf_apply_gpu",  # the cupy-op chain the fused bf_apply kernel replaced; test_bf_apply_fused compares the kernel against it value for value
    "_codes_from_edges_gpu",  # the cupy-op bin coder the disp_bin_codes kernel replaced; test_dispersion_column_kernel compares them
    "_emit_kind_gpu",  # the cupy-op candidate emitter the disp_columns kernel replaced; test_dispersion_column_kernel compares them
    "rank_codes_kernel",  # the one-thread-an-element rank codes kernel, the reference of rank_codes_tiled_kernel (test_rank_codes_by_select compares their codes)
    "_finite_columns_rowmajor",  # the branching row-major finite scan, the reference of _finite_columns_rowmajor_branchfree (test_fit_finite_memo compares their flags)
    "_finite_columns_rowmajor_at",  # the branching picked-column finite scan, the reference of _finite_columns_rowmajor_at_branchfree (same test)
    "_finite_columns_rowmajor_branchfree",  # the column-block branch-free finite scan, not the default since _finite_columns_rowblocks (test_fit_finite_memo compares their flags)
    "_finite_columns_rowmajor_at_branchfree",  # the column-block branch-free picked-column scan, not the default since _finite_columns_rowblocks_at (same test)
    "_hash_column_views_bytes",  # the byte-digest frame hash through tiled transposes, not the default since the column-scan digests of _hash_column_views
    "_kernel_v1",  # the first quantile_select build, the reference of _kernel_v2 (test_quantile_select_gpu compares their keys and counts)
    "_column_scan_njit",  # the branching degenerate-column scan, the reference of _column_scan_branchfree_njit (test_degenerate_branchfree_scan compares all four outputs)
    "_fused_column",  # the per-candidate cupy build of one dispersion column, the reference of the one-launch disp_columns kernel (test_dispersion_column_kernel)
    "fourier_block_host",  # the numba host evaluation of the Fourier / chirp block, the reference the device fourier_block is checked against (test_fourier_block_host_twin)
    "_rff_analytic_mixed_partial_energy",  # the closed-form mixed-partial energy of the RFF seeder, the oracle test_gradient_energy_gram checks the sampled estimate against
    "_host_numpy",  # the numpy references of the top-gains and pair-correlation kernels; the *_backend_ktc tests compare the device and njit forms to them
    "_fingerprint_weights",  # the per-row weights of the fingerprint chain, the reference of the fused kernel (test_bin_fingerprint_fused_equals_chain)
    "_spearman_corr",  # the scipy form of one column, the reference of _spearman_corr_batch (test_biz_val_monotonic_stability_batched_spearman_equivalence)
    "score_pairs_gpu",  # the screen twin of the pair residual kernel, compared to the host form by test__pair_residual_screen_twin (keep-all-kernels rule)
    "kernel_counts",  # the registry factory the register-pressure test compiles the counts kernel through
    "show_classifier_calibration",  # the stub defined when the private finance package is absent; callers import the name
    "_member_pct_ranks_numpy",  # the numpy oracle of the nogil numba member-rank kernel; test_member_pct_ranks_kernel compares them
    "_bspline_basis_values_numpy",  # the numpy oracle of the compiled B-spline twin; test_bspline_basis_kernel compares them
    "fit_logistic_ridge_newton_numpy",  # the numpy Newton reference of the gate fit; test_gate_newton_kernel compares them
    "masked_abs_spearman_many",  # the first batched Spearman; v2 (presorted rows) is the production path, test_eng_dedup_presorted_spearman compares them
    "_binagg_null_calibrated_floor",  # the sequential per-permutation null; the batched twin is production, its parity is test_resident_mi_candidate_cache
    "fits_shared",  # the shared-memory fit predicate of the k3 kernel; test_honest_null_k3 exercises the kernel it gates
    "launch_k3",  # the k3 honest-null launcher, a measured variant kept under test; test_honest_null_k3 checks its output
    "get_kernel_k4f",  # the float-gain k4 kernel, rejected as too coarse for the significance test (see _honest_null_k4); test_honest_null_k4 pins that
    "_nml_regret_legacy",  # the regret formula mah shipped with (wrong scale and signs), kept as the reference the repaired _nml_regret is measured against (test_mah_merge_criterion pins how far it understated)
    "_prepare_columns_numpy",  # the numpy form of the Kraskov column preparation, the oracle the njit _prepare_columns is checked against (test_ksg_cd_fast)
    "_ordinal_pattern_ids_numpy",  # the numpy form of ordinal_pattern_ids, its reference in test_ordinal_pattern_fast_paths_equal
    "_operand_uplift_null_bar_reference",  # the serial reference of operand_uplift_null_bar (a fresh generator and a Python loop per call), kept for the equivalence test test_operand_uplift_null_bar_bank
    "_oof_gather_into_kernel",  # the elementwise kernel that writes the cast OOF gather into a caller-owned output in one launch; exercised by test_binagg_multi_gather and listed in the offline elementwise sources
    "kernel_staged",  # the staged external-value candidate kernel's factory for the register-pressure registry (test_cuda_kernel_register_pressure); production launches it through fused_extval_candidates_staged
    "kernel_flagged_small_classes",  # the int8-label instance of the flagged discrete-target KSG kernel, a registry factory like kernel_small_classes (production calls kernel_flagged with int8 labels)
    "kernel_flagged_skip_small_classes",  # the int8-label instance of the KSG tie-skip kernel, a registry factory like kernel_flagged_small_classes (production calls kernel_flagged_skip with int8 labels)
    "kernel_small_classes",  # the int8-label instance of the discrete-target KSG kernel, a factory of its own because the register-pressure registry compiles one entry per factory (test_cuda_kernel_register_pressure)
}

#: Opt-in and rejected-by-measurement library functions of 2026-11-21/22 that no production path calls by default: each is kept runnable (new variants are new functions, the old ones stay)
#: and carries its own test; restoring a caller would route production to a path that was measured slower or that changes the selection.
_KEPT_OPTIN_VARIANTS = {
    "fold_cell_moments_deterministic",  # the deterministic cell-moments kernel (no atomic accumulation), opt-in; test_cell_moments_deterministic
    "masked_cell_moments_deterministic",  # same, masked variant
    "clear_blocked_sample_hashes",  # the fit-end release of the blocked-sample hash set of the unified FE gate; it IS called at the fit end, by NAME through the string registry _fit_scoped_release._RELEASERS, which this check cannot follow
    "clear_label_bits_cache",  # the fit-end release of the packed label blocks of the max-null kernel; it IS called at the fit end, by NAME through the string registry _fit_scoped_release._RELEASERS, which this check cannot follow; test_gpu_resource_audit_c
    "_extra_basis_peak_bytes",  # the host-byte estimate of the extra-basis family, built for a host-budget reservation that was rejected (2026-11-21, see the comment above the family)
    "reserves_host_block_budget",  # the decorator form of the host block budget; the reservation on the extra-basis family was rejected, the decorator stays tested (test_host_block_budget)
    "reset_host_block_budget",  # forgets the process-wide budget so the next use sizes it again; the tests and fits that need the current free RAM call it
    "_score_pairs_main_loop_arrays",  # array form of the pair screen's admit / reject loop (860f2fe88), measured slower in the fit than the dict loop, kept off
}

#: Entry points of components that are built and tested but not yet called by the fit. Each one has a named consumer outside the fit and a stated next step; delete the entry when the fit calls it.
_NOT_YET_WIRED = {
    "_residual_and_curvature",  # the one-pass logistic residual and curvature of the accuracy-gate Newton step; the BLAS Newton path still forms them with array expressions, wiring it in would change their rounding order (kept, not deleted)
    "draw_classes",  # the class-label draw of the unary-credit logit null, used only by _benchmarks/profiling/nvprof_unary_credit_null.py; wiring it into production would change the null's RNG draws (kept, not deleted)
    "unit_interval",  # the [0, 1] rescale helper; pinned by tests/feature_selection/filters/test_safe_scale_guards_degenerate_denominators.py and test_safe_scale_unit_interval_nan.py; the min-max replay in hermite_fe does not use it yet
    "plan",  # the scheduling-problem solver of filters/_fe_plan (list scheduling + CP-SAT, bounds, validity check); consumed by _benchmarks/profiling/plan_from_ledger.py and test_fe_plan; the fit's stage scheduler adopts it in the next step of section 2a of the speed plan
}

#: Diagnostic hooks: the docstring says they are not for the production path (every transfer is hashed on the host anyway).
_DIAGNOSTIC_HOOKS = {
    "duplicate_transfer_audit",  # yields a report of repeated device-to-host copies inside a block; a developer tool
}

_OFFLINE_GENERATORS = {
    "generate_probs_from_outcomes",
    "generate_similar_probs",
    "generate_similar_probs_by_ranking",
    "generate_similar_probs_logit_space",
    "generate_similar_probs_random_walk",
    "assess_prediction_band_stability",
    "optimize_persistence_floor_per_class",  # benchmark-only calibration helpers
    "ListAllSkLearnClassifiers",  # interactive discovery print, run by hand
    "MakeSureBlasAndLaPackAreInstalled",  # interactive BLAS/LAPACK diagnostic, run by hand
    "show_sys_ram_usage",  # interactive RAM diagnostic, run by hand
    "_probability_only",  # difficulty-sweep exploration helper for the synthetic generator, run by hand
    "get_tracker_table",  # loads experiment-impact-tracker cost data for offline analysis
    "agg_pipeline_metric",  # hand-run analysis of CV results across pipelines
    "compute_ml_metrics",  # hand-run scoring helper for CV folds, outside the shipped pipeline
    "create_dummy_lagged_predictions",  # synthetic data generator for hand-run demos
    "visualize_prediction_vs_truth",  # hand-run plotting helper for pipeline results
    "plot_beautified_lift",  # hand-run plotting helper for lift curves
    "plot_roc_curve",  # hand-run plotting helper for ROC curves
    "analyze_xgboost_model",  # hand-run diagnostic on a fitted xgboost model
    "explain_top_feature_importances",  # hand-run explanation helper for importances
    "rank_features_by_split_gain",  # hand-run ranking helper for split gains in a report
    "crows_pipeline",  # fairness experiment pipeline for the votenrank study, run by hand
    "stereo_pipeline",  # fairness experiment pipeline for the votenrank study, run by hand
    "winobias_pipeline",  # fairness experiment pipeline for the votenrank study, run by hand
    "naive_gpt2_score",  # fairness baseline score for the votenrank study, run by hand
    "naive_t5_score",  # fairness baseline score for the votenrank study, run by hand
    "naive_masking_score",  # fairness baseline score for the votenrank study, run by hand
    "count_and_plot",  # stability experiment plotting helper, run by hand
    "create_exp_pic",  # stability experiment plotting helper, run by hand
    "evaluate_grouped",  # hand-run demo that reports per-group accuracy for a sample model
    "load_data",  # example-dataset loader for trying the package out by hand
    "get_fe_family_max_concurrency",  # diagnostic reader of the peak FE family concurrency, read by hand
    "phase_ram_snapshot",  # per-phase RAM delta readout for training diagnostics
    "record_phase",  # manual timing backfill for training diagnostics
    "agreement_rate",  # votenrank study metric, run by hand
    "best_unary_transform",  # baseline comparator for the FE benchmarks, run by hand
    "score_triplet_baselines",  # baseline comparator for the triplet FE benchmarks, run by hand
    "replay_cv_results",  # visualisation of a stored CV dump, run by hand
    "example_highd",  # demo that a sliced-MI estimate is near zero on independent samples, run by hand
    "compare_ensembles",  # ensemble comparison plot for hand-run analysis
    "preprocess_glue",  # cleaning of a scraped GLUE leaderboard, run by hand
    "preprocess_sglue",  # cleaning of a scraped SuperGLUE leaderboard, run by hand
    "preprocess_value",  # cleaning of a scraped VALUE leaderboard, run by hand
    "compute_iia",  # votenrank Monte-Carlo IIA study, run by hand
    "kendall_tau",  # votenrank study correlation against the AM ranking, run by hand
}

#: Kernel versions kept deliberately when a faster one replaced them (the repository keeps every version for A/B and
#: fallback): the typed-list DWT pair, the DFS MDLP twin of the BFS default, the CUDA DTW diagonal step, the numba column-
#: stats kernel the benchmark compares against. ``root_null_gain_threshold`` is the shared-threshold root null that the
#: per-permutation root test replaced: one threshold shared across permutations changes accept decisions.
_RETAINED_KERNELS = {
    "root_null_gain_threshold",
    # per-column numpy quantile coder, superseded by the parallel block coder quantile_codes_block (same codes); kept as the reference, parity pinned in
    # tests/feature_selection/filters/test_family_codes_njit_equivalence.py
    "_quantile_codes",
    # permutation-parallel honest null kernel, superseded by the column-parallel honest_null_columns_bycol (2.5x, bit-identical); kept as the reference twin
    # (keep-all-kernels rule), parity pinned in tests/feature_selection/discretization/test_mdlp_honest_bycol_equivalence.py
    "honest_null_columns",
    # count-table family null that still runs one histogram per (permutation, column): measured no faster than the log form (1.0x), superseded by the bit-set kernels
    # (9-17x); kept as the arithmetic reference of the count-table formula
    "family_null_max_counts",
    "_topn_fixed_r",
    "_topn_fixed_r_parallel",  # keep-all-kernels rule: serial and chunk-parallel top-N kernels kept side by side (A/B), see _shap_proxy_search docstring
    "_wavedec_numba_typedlist",
    "_waverec_numba_typedlist",
    "_mdlp_recurse_validated",
    "_numba_cuda_diagonal_step",
    "_col_stats_float_numba_kernel",
    "_count_le_2d_njit",
    # bit-identity reference twins of the row-major count kernels (keep-all-kernels rule); parity pinned in
    # tests/feature_selection/discretization/test_multiselect_quantile_edges.py
    "_count_le_2d_njit_parallel",
    # measured-rejected device permutation generator (slower than the host kernel at 99 x 2000); kept as the bit-identical parity reference, see its module docstring
    "device_permuted_y_batch",
    # reference twin of the tiled radix quantile kernel (keep-all-kernels rule); parity pinned in
    # tests/feature_selection/discretization/test_multiselect_quantile_edges.py
    "_quantile_edges_2d_radix_njit",
    "_get_mi_mm_from_values_kernel",  # superseded by the length-aware _nek kernel; kept as the original, nothing switches to it
    # retained building block: the resampler now uses _fused_resample_auc, and this counting sort stays as the documented fallback primitive
    "_resample_desc_order_counting",
    # alternative triplet scorer (MI uplift over the best source); the live path uses score_triplet_cross_basis_by_cmi and no switch reaches this one;
    # exercised by tests/feature_selection/mrmr/biz_val/test_biz_value_mrmr_scorers/test_triplet_cross_basis.py
    "score_triplet_cross_basis_by_mi_uplift",
    "_plugin_mi_from_counts",  # plug-in MI helper of the retained uplift scorer above; no live caller
    "_discrete_score_numpy_loop",  # original per-class reference for the discrete path, kept as the fallback; no switch reaches it
    "_ks_statistic_numpy",  # reference KS kept callable as the fallback; no switch reaches it
    "_project_single_head_njit",  # parallel single-head projection kept for the no-BLAS fallback and parity; no switch reaches it
    "arrayCountingArgSortThreaded",  # parallel counterpart of the counting argsort; the production path uses the serial form and no switch reaches this one
    "arrayCountingArgSortAndUniqueValuesThreaded",  # parallel counterpart of the counting argsort with unique values; no switch reaches it
    "arrayMinMaxParallel",  # parallel counterpart of the min/max scan; no switch reaches it
    "naive_mean_var_two_pass_seq",  # naive A/B variant kept for the numerical-stability bench; the bench chose the default path and no switch reaches this one
    "naive_moments_two_pass_seq",  # naive A/B variant kept for the numerical-stability bench; the bench chose the default path and no switch reaches this one
    "_fused_regression_welford_par",  # parallel fused Welford regression kernel kept as an alternative; no switch reaches it
    "compute_nunique_mode_quantiles_numba",  # marked not recommended in its own docstring; the numpy variant is the live path
    "kahan_dot_seq",  # compensated-sum alternative kept for the numerical-stability bench
    "kahan_sum_seq",  # compensated-sum alternative kept for the numerical-stability bench
    "kahan_two_pass_var_seq",  # compensated two-pass variance kept for the numerical-stability bench
    "welford_mean_var_seq",  # single-pass Welford kept for the numerical-stability bench
    "welford_moments_seq",  # single-pass Welford moments kept for the numerical-stability bench
    "_rff_analytic_mixed_partial_energy_loop",  # per-pair reference kernel kept for the exact RFF energy check
    "_combine_factorize_serial_njit",  # fully-serial reference of the combine-factorize kernel, kept as the baseline
    "_pack_for_bitmap_numpy",  # numpy reference packer kept for the bit-identity bench and test
    "_fused_regression_welford_seq",  # sequential fused Welford regression kernel kept as the alternative to the parallel one
    "dtw_cupy_full",  # pre-CPX-P0-2 full-matrix DTW kept as an alternative backend; no switch reaches it
    # fused 1-D quantile discretiser measured 0.58-0.74x of numpy nanpercentile+searchsorted on the dev card; kept for re-bench on other hardware
    "_quantile_codes_1d_njit",
    # two-reduction entropy+occupancy over a count vector; the histogram pass now fuses the occupied-cell count in one launch, kept as the unfused form
    "_ent_from_counts",
    "_nnz_from_counts",  # occupied-cell count reduction over a count vector; replaced by the fused histogram atomicAdd count, kept as the unfused form
    # joblib-worker form of the null-accumulating kernel; mi_direct runs parallel_mi_prange_with_null since the joblib pool was retired, exercised in
    # tests/feature_selection/biz_val/test_biz_val_filters_permutation.py
    "parallel_mi_with_null",
    # Besag-Clifford form of the null-accumulating kernel; mi_direct runs parallel_mi_prange_with_null, exercised in
    # tests/feature_selection/biz_val/test_biz_val_filters_permutation.py
    "parallel_mi_besag_clifford_with_null",
    "_per_cell_raw_moments_njit",  # raw-power moment accumulator; the centered _per_cell_moments_stable replaced it for numerical stability
    # device twin of per_cell_stats_bincount; the resident path calls the centered-moment helper directly, parity in test_binned_numeric_agg_resident.py
    "_per_cell_stats_gpu",
    "_gpu_evaluate_basis_column",  # per-column device port of the basis evaluation; the batched matrix builder is the production path
    # folklore-threshold predecessor of _should_apply_mm_for_pair_analytical, kept as the A/B baseline; the analytic rule replaced it
    "_should_apply_mm_for_pair",
    # unfused reference of the fused row_attention_stage4 aggregates; matches numpy weighted moments in
    # tests/feature_engineering/transformer/test_aggregation_and_smote_reference_kernels.py
    "batch_weighted_mean",
    # unfused reference of the fused row_attention_stage4 aggregates; matches numpy weighted moments in
    # tests/feature_engineering/transformer/test_aggregation_and_smote_reference_kernels.py
    "batch_weighted_std",
    # unfused reference of the fused row_attention_stage4 aggregates; matches numpy weighted moments in
    # tests/feature_engineering/transformer/test_aggregation_and_smote_reference_kernels.py
    "batch_weighted_vector_mean",
    # unfused reference of the fused row_attention_stage4 aggregates; matches numpy weighted moments in
    # tests/feature_engineering/transformer/test_aggregation_and_smote_reference_kernels.py
    "weighted_std_1d",
    # bench-only vectorised twin of smote_synthesize_rowloop, bit-identical (test_aggregation_and_smote_reference_kernels.py); transformers call the
    # *_minority_* variants
    "smote_synthesize_vectorized",
    # gate for skipping the joint cat prep on linear-only runs; measured a net regression (25.05s to 32.48s), kept for future targeted opts
    "_models_need_pandas_cat_prep",
    # version 1 of the packed float32 device argsort (keys built by cupy elementwise ops), replaced by the fused key-build / unpack kernels of 353ed9e70 (12.1 -> 8.1 ms at 32 x 100000)
    "packed_f32_argsort_v1",
}

#: Error metric used by the benchmarks (``_benchmarks/``) and by its own unit test to compare an implementation against a
#: reference. Benchmark-only by design: the shipped pipeline has no relative-error comparison to make.
_BENCHMARK_HELPERS = {"safe_rel_err"}

#: Called, but the pinned py-ci-shared (v1.17.0) cannot see it: a lazy import with an ``except ImportError: f = None``
#: fallback reads as a local shadow there. Fixed upstream in 9b48122; drop this entry when the pin moves past it.
_SCANNER_LAG = {"_fill_bf_batch_njit"}

#: Looked up by name in ``sys.modules`` (``_fit_scoped_release._RELEASERS``) so a never-imported module is not imported to be cleared.
#: The recipe replay helpers are named by string in ``engineered_recipes/_recipe_dispatch.py`` (``_routed(module, name)`` resolves them
#: lazily with importlib), so no call expression exists for the scanner to see.
_NAME_DISPATCHED = {
    "_sweep_place",  # the placement hook of a kernel-tuning sweep module, looked up by name in vars(module) by _ktc_fallback.host_device_sweep, so the sweep puts the inputs on the device outside the timing
    "clear_gpu_operand_table_caches",
    "_apply_unary_credit",
    "_apply_unary_credit_product",
    "_apply_cat_num_residual",
    "_apply_cluster_aggregate",
    "_apply_composite_group_agg_recipe",
    "_apply_conditional_dispersion_recipe",
    "_apply_conditional_quantile_rank_recipe",
    "_apply_conditional_residual_recipe",
    "_apply_count_encoded",
    "_apply_factorize",
    "_apply_frequency_encoded",
    "_apply_group_distance_recipe",
    "_apply_grouped_agg_recipe",
    "_apply_hermite_pair",
    "_apply_hinge_basis",
    "_apply_kfold_target_encoded",
    "_apply_lof_recipe",
    "_apply_mahalanobis_density_recipe",
    "_apply_mi_greedy_transform",
    "_apply_ordinal_pattern_te_recipe",
    "_apply_orth_cluster_basis",
    "_apply_orth_diff_basis",
    "_apply_orth_fourier",
    "_apply_orth_pair_cross",
    "_apply_orth_quadruplet_cross",
    "_apply_orth_spline",
    "_apply_orth_triplet_cross",
    "_apply_orth_univariate",
    "_apply_orth_wavelet",
    "_apply_random_fourier_recipe",
    "_apply_rankgauss_recipe",
    "_apply_rare_category_recipe",
    "_apply_sir_direction_recipe",
    "_apply_target_encoding",
    "_apply_unary_binary",
    "apply_offset_product_recipe",
    "apply_oof_cell2d_recipe",
    "apply_oof_warp1d_recipe",
}

#: Replaced by a faster or more efficient version and kept as the reference the replacement is checked against. Each entry
#: names its replacement; a superseded function with no parity test is a gap, not a reference.
_SUPERSEDED = {
    "_chao_shen_entropy_from_counts",  # the private count-vector form of the Chao-Shen entropy, replaced by chao_shen_entropy_from_counts of filters/_chao_shen (shared coverage basis); agreement on every count vector with a repeated category is pinned in test_chao_shen_duplicates_agree
    "_lnc_correction",  # stub returning 0.0 superseded by _lnc_correction_v2, the canonical NPEET_LNC correction; no implementation to compare, so no parity test (see the docstring in _ksg.py)
    "smote_synthesize_rowloop",  # row-loop SMOTE reference; replaced by smote_synthesize_vectorized (production via smote_synthesize_minority_vectorized)
    "subset_redundancy",  # scalar form of subset_redundancy_many; parity pinned in tests/feature_selection/shap_proxied/test_shap_proxy_calibrate.py
    "subset_uncertainty",  # scalar form of subset_uncertainty_many; parity pinned in tests/feature_selection/shap_proxied/test_shap_proxy_objective.py
    # per-column Python loop replaced by _compute_marginals_packed; parity pinned in
    # tests/feature_selection/shap_proxied/test_shap_proxy_cluster_su_fused_setup.py
    "_pack_bins_for_kernel",
    # deprecated alias of mutual_information_score; parity + DeprecationWarning pinned in tests/calibration/test_mutual_information_rename.py
    "hyvarinen_score",
    # stacks the per-fold tables first; _oof_column_from_table does the same gather on the table already stacked and is what the builder calls
    "_oof_column_gather",
    # per-combo cupy twin of _pair_combo_mi_cupy; parity pinned in tests/feature_selection/gpu/test_usability_pool_cupy_batched_twin.py
    "_pair_combo_mi_cupy_loop",
    "_propose_fourier",  # predecessor of _propose_fourier_both_warps; parity pinned in tests/feature_selection/fe/adaptive/test_propose_fourier_parity.py
    # reference form of the honest-null cut search; the null kernels use the presorted twin, equality pinned in
    # tests/feature_selection/discretization/test_mdlp_presorted_cuts_parity.py
    # dense reference for the fused per-group recency kernels in feature_engineering/recency_aggregation.py (same weight formulas); parity pinned in tests/core/test_recency_weights_fused_parity.py
    "recency_weights",
    "mdlp_inner_cuts",
    # predecessor of score_triplet_cross_basis_by_cmi (the production scorer); kept public, pinned in
    # tests/feature_selection/mrmr/biz_val/test_biz_value_mrmr_scorers/test_triplet_cross_basis.py
    "score_triplet_cross_basis_by_mi_uplift",
    # zero-copy twin of mi_classif_streamed (the production path); kept as its reference, parity pinned in
    # tests/feature_selection/filters/test_streamed_gpu_mi.py::test_streamed_fill_matches_copy_path
    "mi_classif_streamed_fill",
    # scalar reference for _yj_forward (numpy and numba paths); parity pinned in tests/training/composite/transforms/test_yj_forward_scalar_parity.py
    "_yj_forward_scalar",
    "_entropy_binary",  # binary form of _entropy_from_counts; parity pinned in tests/feature_engineering/transformer/test_entropy_binary_parity.py
    "_flags_to_combo_key",  # flag-set form of the oracle key _combo_key; parity pinned in tests/feature_selection/filters/test_flags_combo_key_parity.py
    # now delegates to the metrics registry, the live direction source; parity pinned in tests/training/core/test_metric_direction_parity.py
    "_is_minimise_metric",
    "_default_metric_is_auc",  # the unset-metric check; parity pinned in tests/training/core/test_metric_direction_parity.py
    # index-array form of the live group slices in metrics.ranking._iter_group_slices; parity pinned in tests/reporting/test_per_query_groups_parity.py
    "_per_query_groups",
    # the log term the I_ccs kernel computes inline; the helper re-sum matches it, pinned in
    # tests/feature_selection/filters/test_pointwise_log_ratio_parity.py
    "_pointwise_log_ratio",
    # the cp.fuse per-cell term; the resident MI now runs the fused MI-from-codes RawKernel (0cb9186a0). Formula pinned to numpy in
    # tests/feature_selection/gpu/test_gpu_fused_mi_term.py
    "_get_fused_mi_term",
    "grok_mutual_information_old",  # naive per-cell form of grok_mutual_information; parity pinned in tests/feature_selection/test_grok_mi_old_parity.py
    "_yj_inverse_scalar",  # scalar reference for _yj_inverse; parity pinned in tests/training/composite/transforms/test_yj_inverse_scalar_parity.py
    # standalone form of the fused z**4 moment the analyzer computes inline; parity pinned in tests/training/targets/test_moment_helpers_parity.py
    "_excess_kurtosis",
    "_skewness",  # standalone form of the fused z**3 moment the analyzer computes inline; parity pinned in tests/training/targets/test_moment_helpers_parity.py
    # per-column reference for the vectorised monotone fraction in structural_affinity_scores; parity pinned in
    # tests/training/composite/test_monotone_and_rolling_quantile_parity.py
    "_monotone_fraction",
    # scan-and-sort reference for _sorted_quantile_radius on the live sorted buffer; parity pinned in
    # tests/training/composite/test_monotone_and_rolling_quantile_parity.py
    "_rolling_quantile_radius",
    # two-sort form of _mann_whitney_u_z_v2 (the production kernel); bit-identity pinned in
    # tests/feature_selection/wrappers/test_wrappers_statistical_fixes.py::TestSingleSortKernelsBitIdentical
    "_mann_whitney_u_z",
    # two-sort form of _kruskal_wallis_h_v2 (the production kernel); bit-identity pinned in
    # tests/feature_selection/wrappers/test_wrappers_statistical_fixes.py::TestSingleSortKernelsBitIdentical
    "_kruskal_wallis_h",
    # full-lstsq reference of the Frisch-Waugh rank-1 SSE used by the hinge precheck and scan; parity pinned in
    # tests/feature_selection/filters/test_segmented_sse_fwl_parity.py
    "_segmented_sse",
    "grand_fused_pair_mi",  # unfused form of grand_fused_pair_mi_fused; equality pinned in tests/feature_selection/gpu/test_gpu_resident_fe.py
    # per-stat form of _global_stats_all; equality pinned in tests/feature_selection/fe/test_binned_numeric_agg_fe.py::test_global_stats_all_matches_global_stat
    "_global_stat",
    # scalar reference of the batched OLS solver; equality pinned in tests/training/composite/transforms/test_linear_residual_batched_ols.py
    "_linear_residual_fit_closed",
    # intermediate fused per-group kernel; production runs _group_aware_relevance_fused_njit, bit-parity with per-column _mi_from_edges in
    # test_ranker_fs_group_relevance_identity.py
    "_group_features_mi_njit",
    # merge-only form of _greedy_merge_with_history (which the MAH estimator calls); parity pinned in
    # tests/feature_selection/filters/test_mah_greedy_merge_parity.py
    "_greedy_merge_bins",
    # unhoisted per-pair reference of _maybe_rerank_with_mm; equality pinned in
    # tests/feature_selection/fe/categorical/test_cat_mm_rerank_vs_per_pair_reference.py
    "_compute_pair_ii_mm",
    # per-column OLS form of the closed-form 1 - corr^2 the vectorised structural screen uses; equality pinned in
    # tests/training/composite/discovery/test_residual_variance_ratio_closed_form.py
    "_residual_variance_ratio",
    # full grouping test (integer-valued AND level count); the loop checks integer-valuedness once per matrix and calls the level-count half
    # (_low_card_levels_ok) per column. Kept as the reference the level-only path is pinned against (audit 35-F44);
    # tests/training/composite/discovery/test_cluster35_low_card_check_once.py
    "_is_low_card_integer",
}

#: Valid code path a library user enables by explicit choice; slower than the default, so it is not called in production.
#: Each entry names the switch that reaches it. Empty until a function is classified this way.
_OPT_IN_SLOW: set[str] = {
    "per_fold_stability_select",  # ShapProxiedFS once per outer fold (n_folds fits); opt-in via the function call, ~3-7x the default fit cost
    "proposal_generator",  # cheap-proxy candidate seeds for an external honest search; opt-in via the function call
    "_cv_candidates_incremental",  # bordered normal-equations regression CV path; opt-in by design, the greedy defaults to the exact per-candidate refit (ULP ties flip picks)
    # preprocessing/opt_in_slow.py: each enabled by name via PreprocessingExtensionsConfig.opt_in_slow (default off)
    "resolve_opt_in_slow",  # the dispatcher for the registry above; the config switch is its caller, reached by name
    "adversarial_rebin_categorical",
    "align_feature_direction",
    "analyse_and_clean_features",
    "apply_feature_direction",
    "apply_features_cleaning",
    "apply_gaussian_power_transform",
    "apply_outlier_policy",
    "augment_temporal_drift",
    "augment_to_match_test_distribution",
    "check_feature_direction_stability",
    "clusterize",
    "collapse_rare_categories",
    "compute_naive_outlier_score",
    "compute_outlier_detector_score",
    "drop_rare_features",
    "fragment_df_on_ram_usage_increase",
    "gaussian_power_transform_search",
    "impute_with_missing_indicator",
    "make_ensemble_outlier_scores",
    "outlier_cap_or_missing",
    "regime_conditioned_median_fill",
    "reject_outliers",
    "select_column_transforms",
    "select_outlier_threshold",
    "select_true_last_standardized",
    "sibling_group_cold_start_fill",
    "smoothed_target_encode_column",
    "suggest_non_outlying_data_indices",
    "train_test_support_screen",
    "compute_active_virtual_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_active_virtual_features") in transformer/_suite_adapter.py, off by default
    "compute_adaptive_bandwidth_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_adaptive_bandwidth_attention") in transformer/_suite_adapter.py, off by default
    "compute_adasyn_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_adasyn_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_adversarial_flip_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_adversarial_flip_features") in transformer/_suite_adapter.py, off by default
    "compute_anchor_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_anchor_attention") in transformer/_suite_adapter.py, off by default
    "compute_anomaly_score_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_anomaly_score_features") in transformer/_suite_adapter.py, off by default
    "compute_apriori_itemsets_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_apriori_itemsets_features") in transformer/_suite_adapter.py, off by default
    "compute_autoencoder_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_autoencoder_features") in transformer/_suite_adapter.py, off by default
    "compute_aux_mlp_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_aux_mlp_features") in transformer/_suite_adapter.py, off by default
    "compute_band_conditional_anchor_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_band_conditional_anchor_features") in transformer/_suite_adapter.py, off by default
    "compute_baseline_disagreement_balanced_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_baseline_disagreement_balanced_features") in transformer/_suite_adapter.py, off by default
    "compute_baseline_disagreement_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_baseline_disagreement_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_baseline_disagreement_v2_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_baseline_disagreement_v2_features") in transformer/_suite_adapter.py, off by default
    "compute_baseline_surprise_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_baseline_surprise_features") in transformer/_suite_adapter.py, off by default
    "compute_bgm_clustered_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_bgm_clustered_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_bgmm_density_ratio_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_bgmm_density_ratio_features") in transformer/_suite_adapter.py, off by default
    "compute_bgmm_dual_class_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_bgmm_dual_class_features") in transformer/_suite_adapter.py, off by default
    "compute_bgmm_multiscale_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_bgmm_multiscale_features") in transformer/_suite_adapter.py, off by default
    "compute_bgmm_quantile_bands_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_bgmm_quantile_bands_features") in transformer/_suite_adapter.py, off by default
    "compute_bgmm_virtual_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_bgmm_virtual_features") in transformer/_suite_adapter.py, off by default
    "compute_bidir_residual_band_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_bidir_residual_band_features") in transformer/_suite_adapter.py, off by default
    "compute_boosted_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_boosted_attention") in transformer/_suite_adapter.py, off by default
    "compute_boosting_leaf_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_boosting_leaf_features") in transformer/_suite_adapter.py, off by default
    "compute_borderline_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_borderline_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_class_balanced_hard_row_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_class_balanced_hard_row_features") in transformer/_suite_adapter.py, off by default
    "compute_class_conditional_anchor_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_class_conditional_anchor_attention") in transformer/_suite_adapter.py, off by default
    "compute_class_distance_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_class_distance_features") in transformer/_suite_adapter.py, off by default
    "compute_class_mahalanobis_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_class_mahalanobis_features") in transformer/_suite_adapter.py, off by default
    "compute_cluster_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_cluster_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_conformal_coverage_failure_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_conformal_coverage_failure_features") in transformer/_suite_adapter.py, off by default
    "compute_conformal_locally_adaptive_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_conformal_locally_adaptive_features") in transformer/_suite_adapter.py, off by default
    "compute_counterfactual_substitution_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_counterfactual_substitution_features") in transformer/_suite_adapter.py, off by default
    "compute_cross_feature_reconstruction_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_cross_feature_reconstruction_features") in transformer/_suite_adapter.py, off by default
    "compute_cutmix_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_cutmix_features") in transformer/_suite_adapter.py, off by default
    "compute_decision_region_depth_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_decision_region_depth_features") in transformer/_suite_adapter.py, off by default
    "compute_denoising_autoencoder_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_denoising_autoencoder_features") in transformer/_suite_adapter.py, off by default
    "compute_density_ratio_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_density_ratio_features") in transformer/_suite_adapter.py, off by default
    "compute_density_weighted_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_density_weighted_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_diffusion_noise_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_diffusion_noise_features") in transformer/_suite_adapter.py, off by default
    "compute_disagreement_band_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_disagreement_band_features") in transformer/_suite_adapter.py, off by default
    "compute_distributional_moments_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_distributional_moments_features") in transformer/_suite_adapter.py, off by default
    "compute_fca_closed_concepts_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_fca_closed_concepts_features") in transformer/_suite_adapter.py, off by default
    "compute_fisher_weighted_residual_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_fisher_weighted_residual_features") in transformer/_suite_adapter.py, off by default
    "compute_focal_lgb_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_focal_lgb_features") in transformer/_suite_adapter.py, off by default
    "compute_geodesic_kgraph_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_geodesic_kgraph_features") in transformer/_suite_adapter.py, off by default
    "compute_gradient_direction_agreement_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_gradient_direction_agreement_features") in transformer/_suite_adapter.py, off by default
    "compute_hard_row_attention_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_hard_row_attention_features") in transformer/_suite_adapter.py, off by default
    "compute_ib_baseline_codes_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_ib_baseline_codes_features") in transformer/_suite_adapter.py, off by default
    "compute_inducing_attention_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_inducing_attention_features") in transformer/_suite_adapter.py, off by default
    "compute_jackknife_endpoint_stability_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_jackknife_endpoint_stability_features") in transformer/_suite_adapter.py, off by default
    "compute_ks_shift_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_ks_shift_features") in transformer/_suite_adapter.py, off by default
    "compute_lda_projection_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_lda_projection_features") in transformer/_suite_adapter.py, off by default
    "compute_local_classifier_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_local_classifier_features") in transformer/_suite_adapter.py, off by default
    "compute_local_curvature_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_local_curvature_features") in transformer/_suite_adapter.py, off by default
    "compute_local_density_gradient_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_local_density_gradient_features") in transformer/_suite_adapter.py, off by default
    "compute_local_intrinsic_dim_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_local_intrinsic_dim_features") in transformer/_suite_adapter.py, off by default
    "compute_local_lift_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_local_lift_features") in transformer/_suite_adapter.py, off by default
    "compute_local_linear_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_local_linear_attention") in transformer/_suite_adapter.py, off by default
    "compute_mdl_binning_pairwise_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_mdl_binning_pairwise_features") in transformer/_suite_adapter.py, off by default
    "compute_mixup_boundary_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_mixup_boundary_features") in transformer/_suite_adapter.py, off by default
    "compute_multi_baseline_hard_row_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multi_baseline_hard_row_features") in transformer/_suite_adapter.py, off by default
    "compute_multi_temp_band_attention_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multi_temp_band_attention_features") in transformer/_suite_adapter.py, off by default
    "compute_multi_temp_cbhr_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multi_temp_cbhr_features") in transformer/_suite_adapter.py, off by default
    "compute_multi_temp_residual_band_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multi_temp_residual_band_features") in transformer/_suite_adapter.py, off by default
    "compute_multi_temperature_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multi_temperature_attention") in transformer/_suite_adapter.py, off by default
    "compute_multi_threshold_ordinal_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multi_threshold_ordinal_features") in transformer/_suite_adapter.py, off by default
    "compute_multiscale_rate_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multiscale_rate_features") in transformer/_suite_adapter.py, off by default
    "compute_multiscale_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_multiscale_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_nca_projection_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_nca_projection_features") in transformer/_suite_adapter.py, off by default
    "compute_neighbor_aggregate_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_neighbor_aggregate_features") in transformer/_suite_adapter.py, off by default
    "compute_pairwise_kl_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_pairwise_kl_features") in transformer/_suite_adapter.py, off by default
    "compute_per_class_spectral_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_per_class_spectral_attention") in transformer/_suite_adapter.py, off by default
    "compute_per_column_rff",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_per_column_rff") in transformer/_suite_adapter.py, off by default
    "compute_performer_attention_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_performer_attention_features") in transformer/_suite_adapter.py, off by default
    "compute_persistence_diagram_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_persistence_diagram_features") in transformer/_suite_adapter.py, off by default
    "compute_positional_encoding",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_positional_encoding") in transformer/_suite_adapter.py, off by default
    "compute_pred_augmented_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_pred_augmented_attention") in transformer/_suite_adapter.py, off by default
    "compute_prediction_band_attention_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_prediction_band_attention_features") in transformer/_suite_adapter.py, off by default
    "compute_predictive_info_delta_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_predictive_info_delta_features") in transformer/_suite_adapter.py, off by default
    "compute_pseudo_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_pseudo_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_pure_pos_smote_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_pure_pos_smote_features") in transformer/_suite_adapter.py, off by default
    "compute_quantile_band_attention_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_quantile_band_attention_features") in transformer/_suite_adapter.py, off by default
    "compute_quantile_spread_fan_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_quantile_spread_fan_features") in transformer/_suite_adapter.py, off by default
    "compute_residual_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_residual_attention") in transformer/_suite_adapter.py, off by default
    "compute_residual_band_attention_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_residual_band_attention_features") in transformer/_suite_adapter.py, off by default
    "compute_residual_stratified_distance_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_residual_stratified_distance_features") in transformer/_suite_adapter.py, off by default
    "compute_rf_proximity_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_rf_proximity_attention") in transformer/_suite_adapter.py, off by default
    "compute_rff_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_rff_features") in transformer/_suite_adapter.py, off by default
    "compute_robustness_budget_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_robustness_budget_features") in transformer/_suite_adapter.py, off by default
    "compute_sign_residual_baseline_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_sign_residual_baseline_features") in transformer/_suite_adapter.py, off by default
    "compute_signed_residual_band_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_signed_residual_band_features") in transformer/_suite_adapter.py, off by default
    "compute_smote_distance_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_smote_distance_features") in transformer/_suite_adapter.py, off by default
    "compute_spectral_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_spectral_attention") in transformer/_suite_adapter.py, off by default
    "compute_stacked_quantile_neighbours",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_stacked_quantile_neighbours") in transformer/_suite_adapter.py, off by default
    "compute_stacked_row_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_stacked_row_attention") in transformer/_suite_adapter.py, off by default
    "compute_target_kmeans_codebook_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_target_kmeans_codebook_features") in transformer/_suite_adapter.py, off by default
    "compute_target_quantile_attention",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_target_quantile_attention") in transformer/_suite_adapter.py, off by default
    "compute_tree_path_boolean_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_tree_path_boolean_features") in transformer/_suite_adapter.py, off by default
    "compute_variance_baseline_features",  # transformer catalogue: opt-in via ShortlistTransformerAdapter("compute_variance_baseline_features") in transformer/_suite_adapter.py, off by default
    "wavedec_dispatch",  # opt-in: wavedec_dispatch(..., path="batched") selects the batched DWT; default path="auto" keeps the current choice
    "set_wavedec_dispatch_threshold",  # tunes the row threshold used only when path="auto" (the default)
    "curated_fe_pipelines",  # opt-in: curated_fe_pipelines(...) output passed as FeatureSelectionConfig.custom_pre_pipelines
    "recommended_curated_fe_names",  # opt-in: names to pass to curated_fe_pipelines(names=...)
}

#: PLUGIN_HOOK: an extension point a downstream package calls by name; no in-repo caller by design.
_PLUGIN_HOOKS = {
    "forget_pool_bytes",  # downstream evictor calls it after evicting outside evict_for_budget
    "ensure_batch_mi_noise_gate_tuning",  # refresh-* sweep of the kernel-tuning CLI under _benchmarks (outside the scanned tree)
    "ensure_fe_gpu_binning_tuning",  # refresh-* sweep of the kernel-tuning CLI under _benchmarks (outside the scanned tree)
    "ensure_fe_gpu_pairs_mi_tuning",  # refresh-* sweep of the kernel-tuning CLI under _benchmarks (outside the scanned tree)
}

#: FRAMEWORK_HOOK: invoked by name by a framework (a joblib pool warm-up, a callback); the caller is outside the repo or the framework.
_FRAMEWORK_HOOKS: set[str] = {
    "_pool_warmup_noop",  # joblib pool warm-up callable, handed to the worker pool by reference
}

#: PLANNED: a documented feature whose caller is not written yet; each entry names the feature and the owner decides wire or drop.
_PLANNED: set[str] = {
    # Structure-aware conformal slice carver. TrainingSplitConfig.conformal_size is refused today because no split path reads it; wiring this
    # means carving a third slice through splitting.py, the suite and finalize, which is feature work awaiting the owner.
    "carve_calib_conformal",
}

#: Optional entry points a user calls when they want them; no parity test is required, unlike _SUPERSEDED or _OPT_IN_SLOW.
_OPTIN = {
    "mi_classif_streamed",  # streamed GPU MI for columns that do not fit resident; chosen per fit on large inputs
    "with_mix_base_column",  # target-mix base column the user adds explicitly to a frame
    "precompute_all",  # pre-split warm-up entry point; calls the two stubs below
    "precompute_composite_target_specs",  # stub: raises NotImplementedError until the split-time implementation lands
    "precompute_dummy_baselines",  # stub: raises NotImplementedError until the split-time implementation lands
    # plotly import gate for the viz extra; metrics plotting moved to the reporting renderers, kept as the documented guard for direct metrics.core users
    "_require_plotly",
    "_split_arrays",  # thin wrapper over group_values_by_label (which the charts call directly), kept as the error-analysis module's local entry point
    "_wrap_text",  # thin plotly-flavoured wrapper over wrap_title_lines (the renderers call the measuring twin), kept for fixed-width <br> folding
    "_get_cached_plot_idx",  # LRU-cached scatter subsample index; charts now use subsample_preserving_extremes, kept for fixed-seed uniform subsampling
    "clear_pinned_d2h",  # releases page-locked host memory on request; the buffer is reused across fits for PCIe speed, so no automatic clear
    "disable_native_es_for_slice_stable",  # configs-level twin of the per-model early_stopping_rounds strip done in _train_and_evaluate_val_df_none
    "fill_grid_1d",  # grid sizing for grid-stride kernels; the existing launches are one-element-per-thread, where ceil(n/block) is already exact
    "fe_gpu_resident_enabled",  # env switch for the GPU-resident FE prototype, measured a wall wash so it stays off unless MLFRAME_FE_GPU_RESIDENT is set
    # measured per-host engage rule for the resident pair-combo table; the table is wired only under the strict flag because the non-strict path is not
    # byte-identical
    "pool_table_use_resident",
    "_transform_via",  # single-frame pre_pipeline projection retained for external callers; OOF loops use _transform_pair_via
    "fe_columns",  # frame-agnostic column lister; callers inside the package already know their framework and read .columns directly
    "suppress_numba_warnings",  # scope-local numba warning context manager offered to numba-heavy entry points instead of a global filter
    "unpack_ctx_configs_to_locals",  # lifts the suite's 25-attribute ctx unpack into a dict; the suite body keeps its explicit locals
    # GPU-scored pair recipes as replayable EngineeredRecipe objects; production FE emits recipes on its CPU path, pinned in test_gpu_resident_fe.py
    "gpu_resident_pair_recipes",
    # device rank-binning of a resident column, bit-identical on tie-free data; used by callers that already hold the column on the card
    "rank_bin_codes_gpu_resident",
    "clear_resident_codes_handoff",  # explicit release of the resident-codes handoff; the dispatch no longer clears it unconditionally
    "mi_direct_gpu_batched_streamed",  # streamed twin of mi_direct_gpu_batched for factor matrices that do not fit resident; chosen per fit on large inputs
    "_initialize_mutable_defaults",  # None-to-empty defaults helper re-exported by trainer for legacy imports
    # thread-safe warning guard for the numeric module; its welch call is currently commented out, pinned in tests/utils/test_warning_filters_thread_safe.py
    "_suppress_numeric_warnings",
    # linear half of pair_is_tail_concentrated_rankaware (the call-site predicate), pinned in
    # tests/feature_selection/filters/test_pair_tail_concentration_predicates.py
    "pair_is_tail_concentrated",
    "_column_tie_fraction",  # gate predicate for tie-sensitive shadow kernels; the shipped permutation shadow is tie-agnostic so nothing gates on it yet
    # batched GPU applier for GPU-compatible names; production builds candidates with the fused resident kernels, agreement with the CPU registry pinned in
    # tests/feature_selection/gpu/test_apply_gpu_batched_vs_cpu_registry.py
    "apply_gpu_unary_batched",
    # batched GPU applier for GPU-compatible names; production builds candidates with the fused resident kernels, agreement with the CPU registry pinned in
    # tests/feature_selection/gpu/test_apply_gpu_batched_vs_cpu_registry.py
    "apply_gpu_binary_batched",
    # multi-pair prange entry of the numba polynom optimiser; the dispatcher calls run_numba_kernel_search per pair, tests in
    # test_numba_polynom_optimizer.py
    "optimize_all_pairs_numba_kernel",
    "mdlp_bin_edges_validated",  # significance-gated MDLP research prototype, opt-in by direct call; tested in test_mdlp_nan_handling.py
    # corrector-only reorder of (proxy_loss, subset) candidates; fit step 5 applies the same corrector inline together with the uncertainty penalty and
    # keeps the scores for UCB
    "rerank_candidates",
    # recurrent twin of the MLP override translator; documented as unused until ROBUST_RECURRENT_OVERRIDES_UNDER_DRIFT is populated by a sequence-DGP sweep
    "translate_sklearn_mlp_overrides_to_recurrent_config_kwargs",
}


#: Twins measured against their host form (or the wired device path) and kept as references: each is runnable, tested and listed with its verdict in audits/2026-12-04/profiles/twin_wiring_candidates.md; none is deleted (keep-all-kernels rule).
_MEASURED_REFERENCE_TWINS = {
    # The Fourier cell of the basis FE is one harmonic: one sin or cos per sample on the host (a millisecond for 48k rows) beat the KTC-routed device round trip, which waited behind the fit's other device work (236 calls, 3.7 s, 181 MB); the KTC entry stays runnable and tested, none is deleted (keep-all-kernels rule).
    "fourier_eval_auto",
    # Scalar statistics of one small table: a standalone device placement pays a launch, an upload and a sync (about 0.4 ms) and loses 20x to 240x up to 64 x 16 cells; both parents already run their device form inside their own fused passes, so the twin has no wiring site where it wins (section mi_from_joint_counts_dev against the host function)
    "mi_from_joint_counts_dev",
    "mi_of_hist_dev",
    "two_way_margins_dev",
    "plugin_mi_dev",
    "analytic_p_value_dev",
    "entropy_chao_shen_dev",
    # Superseded by an entry that already sits in the parent of the host form (section Twins superseded by an entry that already sits in their parent)
    "linear_usability_keeps_dev",
    "joint_freqs_2var_dev",
    # the first (pair-sort) form of the HSIC column pass: 9x to 23x slower than the wired bisection-median form hsic_biased_columns_dev, kept as the runnable reference
    "hsic_biased_columns_pairsort_dev",
    # bin_sum_count_masked_dev is a per-column primitive: from host arrays it is 2.6x to 5x slower, and its parent bin_moments_host already has the whole-parent device form bin_moments_gpu
    "bin_sum_count_masked_dev",
    # jmim_score_dev: the parent's batched device path _jmim_scores_device is 17x faster than the per-candidate twin
    "jmim_score_dev",
    # segmented_sse_dev is the twin of _segmented_sse, which is kept only as the full-lstsq reference of _hinge_cut_scan_njit
    "segmented_sse_dev",
    # pearson_columns_dev is the building block of dcor_proxy_columns_dev, whose entry in _orthogonal_meta_scorer_columns_ktc already dispatches the parent
    "pearson_columns_dev",
    # masked_abs_spearman_many_dev is the twin of version 1 of the masked Spearman; production runs version 2 (host) and masked_abs_spearman_device
    "masked_abs_spearman_many_dev",
    # linear_normal_equations_dev does not beat host BLAS even on resident data (FP64 at 1/32 rate, serialised per-row atomics); the wired path is _linear_probes_ktc
    "linear_normal_equations_dev",
    # scan_matrix_dev duplicates the wired scan_matrix_device (a KTC variant); its strided read loses 4x at 200 columns
    "scan_matrix_dev",
    # relevance_from_dense_dev and densify_and_relevance_dev: single-column calls, the host form is faster at every size (3.3 vs 13.8 ms at 1e6 rows) and its callers are njit loops that cannot reach a device function
    "relevance_from_dense_dev",
    "densify_and_relevance_dev",
    # _mutual_information and its twin: superseded by the proposer pass (_proposer_scores_njit / proposer_scores_dev, entry target_transform_proposer_backend); the host form stays as the test oracle
    "_mutual_information",
    "_mutual_information_dev",
    # rolling_stat_past_only_dev duplicates the wired _rolling_window_gpu and is slower at every size
    "rolling_stat_past_only_dev",
    # tail_dep_columns_dev is a second device implementation of the statistic of the wired fe_tail_dep_device path and is 1.9x slower at 200000 rows
    "tail_dep_columns_dev",
    # sort_rows_global and sort_u64_rows_global: the untiled references of the tiled bitonic network, bit-identical, 2.2x to 5x slower; kept as the references the tiled form is pinned against
    "sort_rows_global",
    "sort_u64_rows_global",
    # Helpers of the diff-basis twin: no host caller maps a column through an affine domain on its own (see _orthogonal_diff_basis_fe_ktc.py); nonpoly_cells_dev builds its own domain
    "affine_domain_dev",
    "affine_params",
    "domain_real",
    # _raw_form_values is the oracle helper of the unary-credit KTC tests (tests/feature_selection/gpu/_ktc_oracles.py)
    "_raw_form_values",
    # Hashed MDLP pipeline: the counter-hash holdout path is 12x to 16x slower than the wired honest-null device pipeline and is not a production placement of honest_null_columns_backend; these are its components and references
    "honest_null_columns_bycol_dev",
    "honest_null_columns_bycol_hashed_ref",
    "honest_null_columns_bycol_ref_cuts",
    "accept_split_hashed_dev",
    "accept_split_hashed_ref",
    "codes_at_rows_nan_dev",
    "joint_from_bits_dev",
    "bycol_perm_label_stats_dev",
    "best_split_dev",
    # Hash-holdout OOS honest null: the fused twin is wired through the mdlp_oos_honest_null_backend entry (the host kernel stands where the entry has not measured a win); the wired OOS cut search is mdlp_oos_cuts (oos_mdlp_cuts_dev_hold, explicit holdout)
    "honest_validated_null_columns_hashed_ref",
    "oos_mdlp_cuts_dev",
    "oos_dedupe_dev",
    "oos_cuts_dev_if_tie_free",
    # bayesian_blocks_inner_dev is the one-column public form of the dynamic programme; the wired entry (bayesian_blocks_bin_edges_dev) calls the shared _bb_dp it is built on
    "bayesian_blocks_inner_dev",
    # the first (prefix-scan) form of the permutation null: 3x to 3.5x slower than the host kernel, kept as the runnable reference of the chunked-scan permutation_null_gain_dev
    "permutation_null_gain_prefix_dev",
}


def _production_files() -> list[Path]:
    """Shipped modules only. Benchmarks (``_benchmarks/`` and ``_bench_*`` helpers) keep deliberately-uncalled baselines."""
    return sorted(p for p in repo_files(REPO_ROOT / "src") if "_benchmarks" not in p.as_posix() and not p.name.startswith("_bench_"))


def _uncalled_check():
    """The per-file form of :func:`_scan_uncalled`."""
    from py_ci_shared.uncalled_functions import assert_no_new_uncalled_function

    return assert_no_new_uncalled_function.per_file(
        _production_files(),
        REPO_ROOT,
        BASELINE,
        ignore=_INTERPRETER_INVOKED | _KEPT_KERNEL_VERSIONS | _KEPT_SUPERSEDED_REFERENCES | _KEPT_TEST_REFERENCES | _KEPT_OPTIN_VARIANTS | _DIAGNOSTIC_HOOKS | _NOT_YET_WIRED
        | _PUBLIC_API
        | _REEXPORTED_PUBLIC_API
        | _OFFLINE_GENERATORS
        | _TEST_UTILITIES
        | _RETAINED_KERNELS
        | _BENCHMARK_HELPERS
        | _SCANNER_LAG
        | _NAME_DISPATCHED
        | _SUPERSEDED
        | _PLUGIN_HOOKS
        | _PLANNED
        | _FRAMEWORK_HOOKS
        | _OPT_IN_SLOW
        | _OPTIN
        | _MEASURED_REFERENCE_TWINS,
    )


@checked_per_file(_uncalled_check)
def _scan_uncalled():
    """Call the shared gate; registered for the shared pass."""
    run_check(_uncalled_check())


_uncalled = gates.add(_scan_uncalled)


def test_no_new_function_without_a_caller(request):
    """Kills: a new guard or validator that nothing ever calls."""
    files = _production_files()
    assert len(files) > 1000, f"only {len(files)} production files found -- the scan lost its subject"

    _uncalled()
