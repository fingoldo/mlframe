"""Dispatcher and host kernels of the ``_twin_gpu`` device modules for the FE GPU contract (``fe_gpu_coverage_inventory``): ``TWIN_FAMILIES[twin] = (tuner module, host kernels)``.

Both columns are checked by the contract test, not trusted: the tuner module must register a kernel_tuner entry (``kernel_tuner(`` or ``column_entry(``) and import the twin, and the module that owns the host numba
kernel must carry an ``@njit``. ``host kernels`` are the numba dispatchers the host side of the tuner entry really called, taken from a run of the entry's host function at its smallest sweep row count.
"""

from __future__ import annotations

TWIN_FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "_orthogonal_hsic_fe_twin_gpu": ("_hsic_gpu", ("_orthogonal_hsic_fe._hsic_biased_columns_njit",)),
    "_batch_mi_noise_gate_kernels_twin_gpu": ("_batch_mi_noise_gate_ktc", ("_numba_utils_fe_kernels._gate_from_mi_njit",)),
    "_batch_pair_mi_cuda_shared_fused_twin_gpu": ("_batch_pair_mi_cuda_shared_fused_ktc", ("_batch_pair_mi_cuda_shared_fused._col_min_max_pass",)),
    "_binned_agg_linear_usability_host_work_twin_gpu": (
        "_binned_agg_top_gains_ktc",
        (
            "_binned_agg_linear_usability._cell_sums_kernel",
            "_binned_agg_linear_usability._fold_grams",
            "_binned_agg_linear_usability._standardise_kernel",
            "_binned_agg_top_gains_ktc._top_gains_njit",
        ),
    ),
    "_binned_numeric_agg_fe_twin_gpu": ("_binned_numeric_agg_fe_ktc", ("_binned_numeric_agg_moments._centered_moments_njit",)),
    "_cat_target_encoding_and_weighted_twin_gpu": ("_cat_target_encoding_and_weighted_ktc", ("_cat_target_encoding_and_weighted._cell_sum_cnt_njit",)),
    "_cat_triple_fe_twin_gpu": ("_cat_triple_fe_ktc", ("_numba_utils_shared._plug_in_mi_njit",)),
    "_class_encoding_twin_gpu": ("_joint_entropy_ktc", ("_class_encoding.joint_entropy_2var",)),
    "_composite_group_agg_fe_twin_gpu": ("_composite_group_agg_fe_ktc", ("_composite_group_agg_fe_ktc._residuals_njit",)),
    "_conditional_gate_kernels_twin_gpu": ("_conditional_gate_kernels_ktc", ("_conditional_gate_kernels._gate_mask_grid_njit",)),
    "_confirm_predictor_engineered_twin_gpu": ("_confirm_predictor_engineered_ktc", ("_numba_utils_fe_kernels._occupied_cells_over",)),
    "_orthogonal_elastic_net_gram_twin_gpu": ("_orthogonal_elastic_net_ktc", ("_elastic_net_cd._cd_gram_kernel",)),
    "_fe_accuracy_gate_newton_twin_gpu": ("_fe_accuracy_gate_newton_ktc", ("_fe_accuracy_gate_newton._newton_kernel",)),
    "_fe_auto_escalation_corr_twin_gpu": ("_fe_auto_escalation_corr_ktc", ("_fe_auto_escalation_corr_ktc._rank_corr_njit",)),
    "_fe_auto_escalation_proposers_twin_gpu": ("_fe_auto_escalation_proposers_ktc", ("_fe_auto_escalation_proposers_ktc._abs_corr_njit",)),
    "_fe_batched_mi_guards_twin_gpu": ("_fe_batched_mi_guards_ktc", ("_fe_batched_mi_guards_ktc._range_njit",)),
    "_fe_credit_parsimony_twin_gpu": ("_fe_credit_parsimony_ktc", ("_numba_utils_fe_kernels.oof_squared_error_njit",)),
    "_fe_dominant_candidate_twin_gpu": ("_fe_dominant_candidate_ktc", ("_numba_utils_fe_kernels._code_entropy_njit",)),
    "_fe_gain_stats_twin_gpu": ("_fe_gain_stats_ktc", ("_fe_gain_stats._pointwise_mi_njit",)),
    "_fe_interaction_prerank_twin_gpu": ("_fe_interaction_prerank_ktc", ("_numba_utils_fe_kernels._abs_col_corr_njit",)),
    "_fe_mi_contract_twin_gpu": ("_fe_mi_contract_ktc", ("_fe_mi_contract_ktc._quantize_njit",)),
    "_fe_probe_ridge_twin_gpu": ("_fe_probe_ridge_ktc", ("_fe_probe_ridge._centred_normal_equations_njit",)),
    "_fe_sufficient_summary_twin_gpu": ("_fe_sufficient_summary_ktc", ("_numba_utils_fe_kernels._code_entropy_njit",)),
    "_fe_synergy_screen_twin_gpu": ("_fe_synergy_screen_ktc", ("_fe_synergy_screen._combo_mm_mi_njit",)),
    "_fe_usability_signal_twin_gpu": ("_fe_usability_signal_ktc", ("_fe_usability_signal._abs_pearson_njit",)),
    "_group_distance_fe_twin_gpu": ("_group_distance_fe_ktc", ("_group_distance_fe._wasserstein1_groups_kernel", "_group_distance_fe_ktc._kl_rows_njit")),
    "_hermite_robust_twin_gpu": ("_hermite_robust_ktc", ("_numba_utils_fe_kernels.huber_normal_njit",)),
    "_lof_fe_twin_gpu": ("_lof_scores_ktc", ("_lof_fe._lof_density_njit",)),
    "_mahalanobis_density_fe_twin_gpu": ("_mahalanobis_density_fe_ktc", ("_mahalanobis_density_fe._mahalanobis_d2_njit",)),
    "_mi_greedy_fe_twin_gpu": ("_mi_greedy_fe_ktc", ("_mi_greedy_fe_ktc._binary_njit",)),
    "_missingness_fe_twin_gpu": ("_missingness_fe_ktc", ("_missingness_fe._bitpack_rows_njit",)),
    "_oof_cell2d_fe_twin_gpu": (
        "_oof_cell2d_fe_ktc",
        (
            "_oof_cell2d_fe._cells_njit",
            "arraymath._less_than_or_equal",
            "arraymath.impl",
            "arraymath.less_than_or_equal_complex",
            "builtins.false_impl",
            "builtins.true_impl",
        ),
    ),
    "_ordinal_pattern_fe_twin_gpu": ("_ordinal_pattern_fe_ktc", ("_ordinal_pattern_fe._pattern_ids_njit",)),
    "_orthogonal_cluster_basis_fe_twin_gpu": ("_orthogonal_cluster_basis_fe_ktc", ("_numba_utils_fe_kernels._linear_replay_njit",)),
    "_orthogonal_diff_basis_fe_twin_gpu": (
        "_orthogonal_diff_basis_fe_ktc",
        ("_hermite_basis_eval._hermeval_njit_parallel", "_numba_utils_fe_kernels._pair_diff_njit"),
    ),
    "_orthogonal_meta_scorer_fe_twin_gpu": ("_orthogonal_meta_scorer_columns_ktc", ("_monotonic_stability._ranks_columns_njit",)),
    "_orthogonal_meta_scorer_nonfinite_twin_gpu": ("_orthogonal_meta_scorer_nonfinite_ktc", ("_orthogonal_meta_scorer_nonfinite_ktc._scores_njit",)),
    "_orthogonal_shared_twin_gpu": ("_orthogonal_shared_ktc", ("_orthogonal_shared_ktc._fill_njit",)),
    "_pair_operand_arrays_twin_gpu": ("_pair_operand_arrays_ktc", ("_pair_operand_arrays_ktc._pairs_njit",)),
    "_pairs_setup_corr_twin_gpu": ("_pairs_setup_corr_ktc", ("_pairs_setup_corr_ktc._pairs_njit",)),
    "_periodic_fe_twin_gpu": ("_periodic_fe_ktc", ("_periodic_fe._modular_njit",)),
    "_random_fourier_features_fe_twin_gpu": ("_random_fourier_features_fe_ktc", ("_random_fourier_features_fe_ktc._rff_njit",)),
    "_residual_rescue_fe_twin_gpu": ("_residual_rescue_ols_ktc", ("_numba_utils_fe_kernels.gram_rhs_njit",)),
    "_row_stat_fe_twin_gpu": ("_row_stat_fe_ktc", ("_row_stat_fe._standardise_t_njit",)),
    "_sliced_inverse_regression_fe_twin_gpu": ("_sliced_inverse_regression_ktc", ("_numba_utils_fe_kernels.sir_moments_njit",)),
    "_target_encoding_fe_twin_gpu": ("_target_encoding_fe_ktc", ("_numba_utils_fe_kernels._per_cat_centered_moments_njit",)),
    "_target_encoding_order_stats_twin_gpu": ("_target_encoding_order_stats_ktc", ("_target_encoding_order_stats._global_order_stats_njit",)),
    "_temporal_agg_fe_twin_gpu": (
        "_temporal_agg_fe_ktc",
        ("_temporal_agg_fe._expanding_stat_past_only_njit", "_welford_njit.welford_push", "_welford_njit.welford_std"),
    ),
    "_wavelet_basis_fe_recipes_twin_gpu": ("_wavelet_basis_fe_recipes_ktc", ("_wavelet_basis_fe_recipes_ktc._r2_njit",)),
    "_wavelet_basis_fe_twin_gpu": ("_wavelet_basis_fe_ktc", ("_numba_utils_fe_kernels._codes_by_bisection",)),
}
