Written for: the maintainers reviewing the 24-hour CUDA kernel profiling task.

# Twin wiring candidates: host module reachable in production

Of 126 twin modules: 103 have a production-reachable host module (candidate for a dispatch point), 21 have no host module, 2 are unreachable.
Reachability is per module. Each twin still needs its own call site: the host function it mirrors must be called from reachable code.

- mlframe.feature_selection.filters._adaptive_nbins_twin_gpu -> host mlframe.feature_selection.filters._adaptive_nbins
- mlframe.feature_selection.filters._analytic_mi_null_twin_gpu -> host mlframe.feature_selection.filters._analytic_mi_null
- mlframe.feature_selection.filters._batch_mi_noise_gate_kernels_twin_gpu -> host mlframe.feature_selection.filters._batch_mi_noise_gate_kernels
- mlframe.feature_selection.filters._batch_pair_mi_cuda_kernels_twin_gpu -> host mlframe.feature_selection.filters._batch_pair_mi_cuda_kernels
- mlframe.feature_selection.filters._batch_pair_mi_cuda_shared_fused_twin_gpu -> host mlframe.feature_selection.filters._batch_pair_mi_cuda_shared_fused
- mlframe.feature_selection.filters._binned_agg_cheap_mi_twin_gpu -> host mlframe.feature_selection.filters._binned_agg_cheap_mi
- mlframe.feature_selection.filters._binned_agg_linear_usability_twin_gpu -> host mlframe.feature_selection.filters._binned_agg_linear_usability
- mlframe.feature_selection.filters._binned_numeric_agg_fe_twin_gpu -> host mlframe.feature_selection.filters._binned_numeric_agg_fe
- mlframe.feature_selection.filters._bootstrap_rank_mi_njit_twin_gpu -> host mlframe.feature_selection.filters._bootstrap_rank_mi_njit
- mlframe.feature_selection.filters._bur_term_twin_gpu -> host mlframe.feature_selection.filters._bur_term
- mlframe.feature_selection.filters._cat_kway_materialize_twin_gpu -> host mlframe.feature_selection.filters._cat_kway_materialize
- mlframe.feature_selection.filters._cat_target_encoding_and_weighted_twin_gpu -> host mlframe.feature_selection.filters._cat_target_encoding_and_weighted
- mlframe.feature_selection.filters._cat_triple_fe_twin_gpu -> host mlframe.feature_selection.filters._cat_triple_fe
- mlframe.feature_selection.filters._chao_shen_twin_gpu -> host mlframe.feature_selection.filters._chao_shen
- mlframe.feature_selection.filters._cluster_aggregate_twin_gpu -> host mlframe.feature_selection.filters._cluster_aggregate
- mlframe.feature_selection.filters._cmi_perm_stop_twin_gpu -> host mlframe.feature_selection.filters._cmi_perm_stop
- mlframe.feature_selection.filters._cmi_strata_tables_njit_twin_gpu -> host mlframe.feature_selection.filters._cmi_strata_tables_njit
- mlframe.feature_selection.filters._column_gather_twin_gpu -> host mlframe.feature_selection.filters._column_gather
- mlframe.feature_selection.filters._column_scan_twin_gpu -> host mlframe.feature_selection.filters._column_scan
- mlframe.feature_selection.filters._composite_group_agg_fe_twin_gpu -> host mlframe.feature_selection.filters._composite_group_agg_fe
- mlframe.feature_selection.filters._conditional_gate_kernels_twin_gpu -> host mlframe.feature_selection.filters._conditional_gate_kernels
- mlframe.feature_selection.filters._confirm_predictor_engineered_twin_gpu -> host mlframe.feature_selection.filters._confirm_predictor_engineered
- mlframe.feature_selection.filters._device_power_twin_gpu -> host mlframe.feature_selection.filters._device_power
- mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_member_rank_batch_twin_gpu -> host mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_member_rank_batch
- mlframe.feature_selection.filters._extra_fe_families_twin_gpu -> host mlframe.feature_selection.filters._extra_fe_families
- mlframe.feature_selection.filters._family_columns_dedupe_twin_gpu -> host mlframe.feature_selection.filters._family_columns_dedupe
- mlframe.feature_selection.filters._fast_host_ops_twin_gpu -> host mlframe.feature_selection.filters._fast_host_ops
- mlframe.feature_selection.filters._fe_accuracy_gate_newton_twin_gpu -> host mlframe.feature_selection.filters._fe_accuracy_gate_newton
- mlframe.feature_selection.filters._fe_auto_escalation_proposers_twin_gpu -> host mlframe.feature_selection.filters._fe_auto_escalation_proposers
- mlframe.feature_selection.filters._fe_batched_mi_guards_twin_gpu -> host mlframe.feature_selection.filters._fe_batched_mi_guards
- mlframe.feature_selection.filters._fe_credit_parsimony_twin_gpu -> host mlframe.feature_selection.filters._fe_credit_parsimony
- mlframe.feature_selection.filters._fe_dominant_candidate_twin_gpu -> host mlframe.feature_selection.filters._fe_dominant_candidate
- mlframe.feature_selection.filters._fe_gain_stats_twin_gpu -> host mlframe.feature_selection.filters._fe_gain_stats
- mlframe.feature_selection.filters._fe_interaction_prerank_twin_gpu -> host mlframe.feature_selection.filters._fe_interaction_prerank
- mlframe.feature_selection.filters._fe_linear_explainability_twin_gpu -> host mlframe.feature_selection.filters._fe_linear_explainability
- mlframe.feature_selection.filters._fe_mi_contract_twin_gpu -> host mlframe.feature_selection.filters._fe_mi_contract
- mlframe.feature_selection.filters._fe_probe_ridge_twin_gpu -> host mlframe.feature_selection.filters._fe_probe_ridge
- mlframe.feature_selection.filters._fe_sufficient_summary_twin_gpu -> host mlframe.feature_selection.filters._fe_sufficient_summary
- mlframe.feature_selection.filters._fe_synergy_screen_twin_gpu -> host mlframe.feature_selection.filters._fe_synergy_screen
- mlframe.feature_selection.filters._fe_usability_signal_twin_gpu -> host mlframe.feature_selection.filters._fe_usability_signal
- mlframe.feature_selection.filters._fold_cell_stats_twin_gpu -> host mlframe.feature_selection.filters._fold_cell_stats
- mlframe.feature_selection.filters._group_distance_fe_twin_gpu -> host mlframe.feature_selection.filters._group_distance_fe
- mlframe.feature_selection.filters._grouped_quantile_ranks_twin_gpu -> host mlframe.feature_selection.filters._grouped_quantile_ranks
- mlframe.feature_selection.filters._hinge_basis_fe_twin_gpu -> host mlframe.feature_selection.filters._hinge_basis_fe
- mlframe.feature_selection.filters._integer_columns_twin_gpu -> host mlframe.feature_selection.filters._integer_columns
- mlframe.feature_selection.filters._interaction_information_twin_gpu -> host mlframe.feature_selection.filters._interaction_information
- mlframe.feature_selection.filters._jmim_scorer_twin_gpu -> host mlframe.feature_selection.filters._jmim_scorer
- mlframe.feature_selection.filters._ks_stability_twin_gpu -> host mlframe.feature_selection.filters._ks_stability
- mlframe.feature_selection.filters._leak_suspects_twin_gpu -> host mlframe.feature_selection.filters._leak_suspects
- mlframe.feature_selection.filters._ledoit_wolf_twin_gpu -> host mlframe.feature_selection.filters._ledoit_wolf
- mlframe.feature_selection.filters._linear_probes_twin_gpu -> host mlframe.feature_selection.filters._linear_probes
- mlframe.feature_selection.filters._lof_fe_twin_gpu -> host mlframe.feature_selection.filters._lof_fe
- mlframe.feature_selection.filters._mah_twin_gpu -> host mlframe.feature_selection.filters._mah
- mlframe.feature_selection.filters._mahalanobis_density_fe_twin_gpu -> host mlframe.feature_selection.filters._mahalanobis_density_fe
- mlframe.feature_selection.filters._mdlp_honest_bycol_stats_twin_gpu -> host mlframe.feature_selection.filters._mdlp_honest_bycol_stats
- mlframe.feature_selection.filters._mdlp_validated_split_twin_gpu -> host mlframe.feature_selection.filters._mdlp_validated_split
- mlframe.feature_selection.filters._mi_greedy_fe_twin_gpu -> host mlframe.feature_selection.filters._mi_greedy_fe
- mlframe.feature_selection.filters._mi_prange_kernel_twin_gpu -> host mlframe.feature_selection.filters._mi_prange_kernel
- mlframe.feature_selection.filters._missingness_fe_twin_gpu -> host mlframe.feature_selection.filters._missingness_fe
- mlframe.feature_selection.filters._modulus_perm_null_twin_gpu -> host mlframe.feature_selection.filters._modulus_perm_null
- mlframe.feature_selection.filters._monotonic_stability_twin_gpu -> host mlframe.feature_selection.filters._monotonic_stability
- mlframe.feature_selection.filters._mrmr_artifact_entropy_twin_gpu -> host mlframe.feature_selection.filters._mrmr_artifact_entropy
- mlframe.feature_selection.filters._mrmr_degenerate_twin_gpu -> host mlframe.feature_selection.filters._mrmr_degenerate
- mlframe.feature_selection.filters._mrmr_fit_impl._fallback_maxt_twin_gpu -> host mlframe.feature_selection.filters._mrmr_fit_impl._fallback_maxt
- mlframe.feature_selection.filters._numba_utils_cross_module_twin_gpu -> host mlframe.feature_selection.filters._numba_utils_cross_module
- mlframe.feature_selection.filters._numba_utils_root_decision_twin_gpu -> host mlframe.feature_selection.filters._numba_utils_root_decision
- mlframe.feature_selection.filters._oof_cell2d_fe_twin_gpu -> host mlframe.feature_selection.filters._oof_cell2d_fe
- mlframe.feature_selection.filters._ordinal_pattern_fe_twin_gpu -> host mlframe.feature_selection.filters._ordinal_pattern_fe
- mlframe.feature_selection.filters._orthogonal_cluster_basis_fe_twin_gpu -> host mlframe.feature_selection.filters._orthogonal_cluster_basis_fe
- mlframe.feature_selection.filters._orthogonal_diff_basis_fe_twin_gpu -> host mlframe.feature_selection.filters._orthogonal_diff_basis_fe
- mlframe.feature_selection.filters._orthogonal_hsic_fe_twin_gpu -> host mlframe.feature_selection.filters._orthogonal_hsic_fe
- mlframe.feature_selection.filters._orthogonal_meta_scorer_fe_twin_gpu -> host mlframe.feature_selection.filters._orthogonal_meta_scorer_fe
- mlframe.feature_selection.filters._orthogonal_shared_twin_gpu -> host mlframe.feature_selection.filters._orthogonal_shared
- mlframe.feature_selection.filters._orthogonal_tail_dependence_fe_twin_gpu -> host mlframe.feature_selection.filters._orthogonal_tail_dependence_fe
- mlframe.feature_selection.filters._orthogonal_univariate_fe._imbalance_mi_twin_gpu -> host mlframe.feature_selection.filters._orthogonal_univariate_fe._imbalance_mi
- mlframe.feature_selection.filters._pair_operand_arrays_twin_gpu -> host mlframe.feature_selection.filters._pair_operand_arrays
- mlframe.feature_selection.filters._pair_residual_screen_twin_gpu -> host mlframe.feature_selection.filters._pair_residual_screen
- mlframe.feature_selection.filters._periodic_fe_twin_gpu -> host mlframe.feature_selection.filters._periodic_fe
- mlframe.feature_selection.filters._pid_decomposition_twin_gpu -> host mlframe.feature_selection.filters._pid_decomposition
- mlframe.feature_selection.filters._random_fourier_features_fe_twin_gpu -> host mlframe.feature_selection.filters._random_fourier_features_fe
- mlframe.feature_selection.filters._relative_uplift_twin_gpu -> host mlframe.feature_selection.filters._relative_uplift
- mlframe.feature_selection.filters._residual_rescue_fe_twin_gpu -> host mlframe.feature_selection.filters._residual_rescue_fe
- mlframe.feature_selection.filters._row_stat_fe_twin_gpu -> host mlframe.feature_selection.filters._row_stat_fe
- mlframe.feature_selection.filters._safe_scale_twin_gpu -> host mlframe.feature_selection.filters._safe_scale
- mlframe.feature_selection.filters._sliced_inverse_regression_fe_twin_gpu -> host mlframe.feature_selection.filters._sliced_inverse_regression_fe
- mlframe.feature_selection.filters._stability_cluster_twin_gpu -> host mlframe.feature_selection.filters._stability_cluster
- mlframe.feature_selection.filters._streaming_ridge_probe_twin_gpu -> host mlframe.feature_selection.filters._streaming_ridge_probe
- mlframe.feature_selection.filters._synergy_detector_twin_gpu -> host mlframe.feature_selection.filters._synergy_detector
- mlframe.feature_selection.filters._target_encoding_fe_twin_gpu -> host mlframe.feature_selection.filters._target_encoding_fe
- mlframe.feature_selection.filters._target_encoding_order_stats_twin_gpu -> host mlframe.feature_selection.filters._target_encoding_order_stats
- mlframe.feature_selection.filters._temporal_agg_fe_rolling_twin_gpu -> host mlframe.feature_selection.filters._temporal_agg_fe_rolling
- mlframe.feature_selection.filters._temporal_agg_fe_twin_gpu -> host mlframe.feature_selection.filters._temporal_agg_fe
- mlframe.feature_selection.filters._unary_credit_stats_twin_gpu -> host mlframe.feature_selection.filters._unary_credit_stats
- mlframe.feature_selection.filters._wavelet_basis_fe_recipes_twin_gpu -> host mlframe.feature_selection.filters._wavelet_basis_fe_recipes
- mlframe.feature_selection.filters._wavelet_basis_fe_twin_gpu -> host mlframe.feature_selection.filters._wavelet_basis_fe
- mlframe.feature_selection.filters.bases_twin_gpu -> host mlframe.feature_selection.filters.bases
- mlframe.feature_selection.filters.correlated_features_twin_gpu -> host mlframe.feature_selection.filters.correlated_features
- mlframe.feature_selection.filters.discretization._quantile_radix_twin_gpu -> host mlframe.feature_selection.filters.discretization._quantile_radix
- mlframe.feature_selection.filters.hermite_fe._hermite_robust_twin_gpu -> host mlframe.feature_selection.filters.hermite_fe._hermite_robust
- mlframe.feature_selection.filters.info_theory._batch_kernels_densify_twin_gpu -> host mlframe.feature_selection.filters.info_theory._batch_kernels_densify
- mlframe.feature_selection.filters.info_theory._class_mi_kernels_twin_gpu -> host mlframe.feature_selection.filters.info_theory._class_mi_kernels
- mlframe.feature_selection.filters.info_theory._entropy_kernels_twin_gpu -> host mlframe.feature_selection.filters.info_theory._entropy_kernels
- mlframe.feature_selection.filters.supervised_binning_twin_gpu -> host mlframe.feature_selection.filters.supervised_binning

## Twins with no host module (need a new dispatch design)
- mlframe.feature_selection.filters._apply_minmax_twin_gpu
- mlframe.feature_selection.filters._binned_agg_linear_usability_host_work_twin_gpu
- mlframe.feature_selection.filters._class_encoding_twin_gpu
- mlframe.feature_selection.filters._column_fingerprints_twin_gpu
- mlframe.feature_selection.filters._dense_relevance_twin_gpu
- mlframe.feature_selection.filters._discretization_edges_twin_gpu
- mlframe.feature_selection.filters._eng_dedup_batch_corr_twin_gpu
- mlframe.feature_selection.filters._fe_auto_escalation_corr_twin_gpu
- mlframe.feature_selection.filters._gather_code_columns_twin_gpu
- mlframe.feature_selection.filters._grouped_agg_moments_twin_gpu
- mlframe.feature_selection.filters._ksg_count_within_eps_twin_gpu
- mlframe.feature_selection.filters._mdlp_honest_bycol_njit_sorted_twin_gpu
- mlframe.feature_selection.filters._mdlp_honest_split_twin_gpu
- mlframe.feature_selection.filters._mdlp_oos_honest_null_twin_gpu
- mlframe.feature_selection.filters._mdlp_oos_honest_twin_gpu
- mlframe.feature_selection.filters._mm_mi_twin_gpu
- mlframe.feature_selection.filters._orthogonal_meta_scorer_nonfinite_twin_gpu
- mlframe.feature_selection.filters._pairs_setup_corr_twin_gpu
- mlframe.feature_selection.filters._plugin_mi_twin_gpu
- mlframe.feature_selection.filters._quantile_crossing_cuts_twin_gpu
- mlframe.feature_selection.filters.info_theory._group_blocked_mi_twin_gpu

## Candidate check: _numba_utils_cross_module_twin_gpu (analytic p-value)
Production call sites of the host scalar _analytic_p_value:
- _numba_utils_root_decision.py:216 and _numba_utils_cross_module.py:403: inside njit kernels, not callable from Python.
- _mdlp_honest_bycol_hashed_pipeline.py:116: Python loop, one scalar per tree node. A device call per node costs more than the value (milliseconds of transfer and sync).
- _honest_null_device.py:326: inside a prange njit loop.

Device wins only on batches (12.5 ms for 1e6 values against about 750 ms on host). A drop-in dispatch is not possible here: the pipeline must first collect the candidates of a level into one batch. That is a pipeline redesign, not a dispatch point, so it is not wired now.

## Verified pairs (device entry point of a twin, host function it mirrors, production caller in a Python loop)
Pairs found by name (twin *_dev entry point, host function with the same base name) and checked against the syntax tree:
34 pairs, 29 with a production caller. Name-only matches can be unrelated functions: check each before wiring.

First checked candidate: compute_mi_from_classes (info_theory/_class_mi_kernels, device compute_mi_from_classes_dev).
Production caller: cat_interactions.py line 246, Python loop over candidate indices, one call per candidate with array arguments
of n rows. The work per call is n, so a dispatch point per call with the row count as the KTC key fits this loop.
Not yet measured or wired.

## Measured: compute_mi_from_classes (cat_interactions.py per-candidate call)
Inputs: 8 x 2 classes, counts as freqs (the value is negative because the freqs are counts, not probabilities; both sides agree).
Median wall per call, host / device (device includes the upload and the sync):
- n=1e4: host 0.027 ms, device 1.04 ms
- n=1e5: host 0.206 ms, device 1.25 ms
- n=1e6: host 1.93 ms, device 10.5 ms
Values equal to 12 digits at all sizes. The device loses everywhere; the per-call fixed cost (about 1 ms) dominates.
Decision: not wired. KTC on this host would keep the host path, so a dispatch point adds no benefit here.

## plugin_mi_of_codes (_gain_stats_codes_gpu.py:273): already covered
plugin_mi_columns decides the side with quantile_codes_on_device (the tuner) and runs its own device kernel (_plugin_mi_of_device_codes);
line 273 is the host branch after that decision. The twin plugin_mi_of_codes_dev is not needed at this call site.

## Wiring status after the dispatch pass (2026-12-04)
Wired through KTC (spec with the four placements, call site edited, kernel profiled and optimised, then the sweep, in that order):
searchsorted_right, compute_mi_from_classes, weighted_class_freqs, entropy, entropy_miller_madow, standardise, unit_interval, robust_scaled, small_power,
fit_ridge_closed_form, fit_logistic_ridge_newton, ledoit_wolf_fit, abs_pearson, is_integer_col, fold_cell_sum_cnt, pointwise_mi (with paired_gain_se and
plugin_mi_of_codes built on it), gather_columns_cm, column_histograms, global order statistics of the target.
No production call site, so nothing to wire (the name match is a different use): jmim_score (re-export only; `_jmim_scores_device` is the live path), lof_scores (reference
oracle; `hybrid_lof_fe` uses `_lof_gpu`), quantize_mi_tiebreak (scalar host function, array twin), plugin_mi_of_codes at `_gain_stats_codes_gpu.py` (own tuner).
Blocked by a seam: chao_shen_mi and compute_relevance_score / compute_su_from_classes (called from njit code), root_decision_packed (njit caller), ks_statistic (the caller
needs the scipy p-value too), MDLP out-of-sample null path (njit prange caller; the Python-loop provider exists in `_mdlp_oos_null_pyloop.py`).

## Second pass: twins whose host function lives in another module
Wired through KTC the same way (spec with four placements, call site, profile and optimisation, then sweep): `_apply_minmax` (hermite replay), `_gather_code_columns`
(permuted-target binner), `_mm_mi` (grouped aggregation uplift), `joint_entropy_2var` (friend graph and DCD pair SU), `average_ranks_many` (engineered-duplicate scan),
`_count_within_eps` (KSG).
Blocked by an njit caller (no Python seam): `_relevance_from_dense`, `_quantile_crossing_cuts` (called inside `_quantile_bin_njit`), `_plugin_mi` (inside a prange loop of
`_pairs_operand_floor`). Batch twins of a scalar Python loop (`pair_synergy_corr_dev`, `nonfinite_column_scores_dev`, `duplicate_operand_rank_corr_dev`) need their callers
restructured into batches first.

## Third pass

Wired with a KTC entry (four placements), call-site dispatcher and test: `knuth_best_M` (`knuth_best_M_backend`, new `multi` kernel, host wins on the measured host), `pair_synergy_corr` (`pair_synergy_corr_backend`, device wins; `_pairs_setup` now measures a chunk of 32 pairs per call), `nonfinite_column_scores` (`nonfinite_column_scores_backend`, device wins), `column_fingerprints` (`column_fingerprints_backend`, host wins: one thread per column over a sequential hash chain), `grouped_agg_moments` (`grouped_agg_moments_backend`, device from 1M rows), `group_blocked_mi` (`group_blocked_mi_backend`, 18x over host on resident data).

Not wired: `joint_freqs_2var_dev` has no free call site. Its callers either feed `entropy(...)` only (already served by `joint_entropy_2var_backend`) or sit inside njit code (`_entropy_xz_fused`), which cannot reach a device twin.

## Host-twin audit before the sweeps

A sweep against a naive host gives a wrong verdict, so every wired entry's host path was timed and, where it was numpy/pandas glue, replaced by a compiled one (the old form stays as the test oracle). Entries re-swept with the new host (salt bumped):

| entry | host before -> after | verdict |
|---|---|---|
| binned_agg_top_gains (32000 draws) | 1814 ms -> 94 ms | host at 500 draws, device at 32000 |
| pair_synergy_corr (1M rows x 16 pairs) | 2691 ms -> 222 ms | host at 10k rows, device at 1M |
| ksg_count_within_eps (1M / 4M rows) | 1233 / 7990 ms -> 184 / 1208 ms | device |
| nonfinite_column_scores (200k rows x 8) | 755 ms -> 169 ms | host at 2k, device at 200k |
| duplicate_operand_rank_corr (200k rows x 6 pairs) | 686 ms -> 153 ms | device |
| standardise (2M x 8) | 549 ms -> 185 ms | host at 20k, device at 2M |
| robust_scaled (2M) | 89 ms -> 58 ms | host at 20k, device at 2M |
| integer_column (8M) | 76 ms -> 8.9 ms | host |
| ledoit_wolf | duplicate Gram product removed | device |

Already compiled hosts, nothing to replace: class_mi, weighted_class_freqs, entropy, joint_entropy, minmax_replay, gather_code_columns, average_ranks, column_fingerprints, group_blocked_mi, fold_cell, pointwise_mi, abs_pearson, column_gather, column_histograms, knuth_best_M, Bayesian Blocks core. Ridge is BLAS bound (syrk on the shared buffer).

Kernel work in this pass: `linear_gains_once` (fold sums once, order decoded to a transposed matrix; kernel 26.0 -> 15.6 ms at 32000 draws, occupancy 0.31 -> 0.50, gld 30% -> 55%, FP64 bound on this GPU); `knuth_scores_multi`.

### mi_prange (permutation MI twin), profile and rejected attempt

nvprof at 1M rows, 16 permutations: `parallel_mi_prange_perm` is 99.6% of device time, occupancy 0.33, sm_efficiency 97%, gld_efficiency 26%. The shuffle is the serial
Fisher-Yates recurrence of the host generator (one thread per block, dependent random reads and writes of the scratch row), so it is latency-bound and cannot be split without changing the
stream. Tried: 32-bit remainder instead of the 64-bit one (bit-identical while j + 1 fits in 32 bits): 1M rows 419.6 ms against 388.9 ms before, no gain, reverted. The host njit (122-129 ms)
wins at every swept size on this card; KTC keeps host here.

### Sweep verdicts, batch of 2026-12-04 (host optimised first)

spearman_corr_batch: device at 10k and 1M rows (host rank loop now parallel njit, 2.2x faster; 500k rows 930 ms host against 440 ms device). dcor_proxy_columns: device (host 163 ms, device 37.5 ms at 100k).
relative_uplift: host (njit 11.8 ms against device 37 ms at 10M). residual_rescue_ols and _gram: host. leak_score: host at 10k, device at 1M. logistic_loss_residual: host at 10k, device at 1M expected (51.6 against 11.4 ms).
sir_fit: see sweep_many.txt. mi_prange: host (device latency-bound serial shuffle, see above).

### Kernel profile notes, fourth pass

- group_moments: the segmented-moments kernel is 9% of the device time at 1M rows (2.9 ms of about 100 ms); the rest is the host-to-device copy (39%), the bitonic (code, row) sort (38%) and the row gather (7%). The sort is now a stable `cp.argsort` (3.6 ms against 13.7 ms) and the kernel has a tiled variant with coalesced loads (`variant="tiled"`, the old one stays as `"classic"`). 1M rows, 2000 groups, 16 columns: 63.3 ms to 50.9 ms.
- column_fingerprints: time per call is independent of the block size and of the column count (64 or 512 columns, 128 or 256 threads, same time): the serial FNV chain per column (kept bit-identical, rows cannot be split) is latency-bound. An unrolled variant that loads eight rows ahead of the chain: 200k rows x 512 columns 44.0 ms to 31.9 ms, same fingerprints. The host wins the sweep at 10k and 1M rows.
- Bayesian Blocks dynamic programme: already one block walking R in order with a block reduction over the start points (as a cooperative redesign would do); 1.3 s at 10k rows on host and device alike, because the fitness is double precision (this card runs double at 1/32 of single) and only one SM works. No further change without giving up the double-precision tie rule.
- root_decision_packed: only called by the hashed bycol pipeline (`_mdlp_honest_bycol_hashed_pipeline.py`), which is not the production path of the honest null (production is `honest_null_columns_backend`, host `honest_null_columns_bycol` against `honest_null_columns_device`). Its kernel (gld 76%) is left until the hashed pipeline is given a production role: that pipeline draws its holdout from a counter hash instead of the permuted labels the production call passes, so wiring it as a third placement of the honest-null entry changes the null stream (statistically, not bit-for-bit, equivalent) and needs a selection-equivalence run on real data first.

## Proposals for the 48 twins without a caller (gate: test_no_new_function_without_a_caller)

Parent found by AST climb through njit callers to the first plain-Python function.

| Twin | Plain-Python parent | Proposal |
|---|---|---|
| `mi_from_joint_counts_dev` (batch_pair_mi, binned_agg_cheap_mi) | `batch_pair_mi_cuda_row_chunked`, `_cheap_mi_group_selection` | Parent-level entry: device twin fused inside parent, KTC chooses parent placement |
| `linear_usability_keeps_dev` | `_run` in `_binned_numeric_agg_redundancy.py` | Parent-level entry over `_run` keep decision |
| `mi_of_hist_dev` | `bootstrap_rank_mi` | Parent-level entry (`bootstrap_rank_mi` host vs device) |
| `joint_freqs_2var_dev` | `batched_member_relevance`, `_cpu_cmi_loop` | Add as device placement of `batched_member_relevance` entry |
| `_mutual_information_dev` | `propose_target_transforms` | Parent-level entry |
| `tail_dep_columns_dev` | `tail_dependence_columns` | Third placement of existing entry |
| `scan_matrix_dev`, `relevance_from_dense_dev`, `densify_and_relevance_dev`, `bin_sum_count_masked_dev`, `linear_normal_equations_dev`, `segmented_sse_dev`, `jmim_score_dev`, `lof_scores_dev`, `analytic_p_value_dev`, `pearson_columns_dev`, `plugin_mi_dev`, `two_way_margins_dev`, `entropy_chao_shen_dev`, `apply_bin_edges_dev`, `quantile_crossing_cuts_dev`, `rolling_stat_past_only_dev`, `masked_abs_spearman_many_dev`, `hsic_biased_columns_dev`, `bayesian_blocks_inner_dev`, `affine_domain_dev` | host is njit-only (no plain-Python caller) | Wire at the first plain-Python parent (the FE `generate_*` / selector function) with a column_entry whose host_fn is that parent; where the parent is inside a numba loop, keep twin as device-only and record why |
| `_mdlp_*` (15) incl. `honest_null_columns_bycol_dev`, `best_split_dev`, `oos_*` | `honest_null_columns_backend` | Device placement of one entry; validated by selection equivalence (user: bitwise match not required) |
| `precompute_heavy_tail_flags` | none | Wire into per-column heavy-tail detection to prefill `_HEAVY_TAIL_FLAGS`, otherwise delete with its test |
| `sort_rows_global`, `sort_u64_rows_global` | none (superseded by `cp.argsort(kind="stable")`) | Delete after confirming no kernel references |
| `_raw_form_values`, `affine_params`, `domain_real` | helpers | Inline or move to tests oracles |

### tail_dep_columns_dev against the wired device path (fe_tail_dep_device)

The host `tail_dependence_columns` already routes to `_tail_dependence_gpu.tail_dependence_columns_device` through the KTC entry `fe_tail_dep_device`; the twin is a second device implementation of the same statistic (bitonic rank sort), equal to the host at 1e-12 on all shapes below.

| k x n | wired device path | twin | host |
|---|---|---|---|
| 8 x 20000 | 8.27 ms | 6.31 ms | 13.09 ms |
| 64 x 20000 | 24.08 ms | 29.05 ms | 27.77 ms |
| 16 x 200000 | 54.79 ms | 104.82 ms | 97.17 ms |

The twin wins only at the smallest shape (2 ms) and loses by 2x at 200000 rows, so it is not the default; kept as an alternative variant, a third device choice would need the sweep to carry named device variants.

### Strided-read kernels: column-major cache

The row-major strided read is kept where a copy is made for a single call (copy 1.9 to 25 ms against 0.35 to 3.6 ms of the read). A column-major copy built once by `resident_column_major` and shared reads 2x to 3x faster (joint_counts F = 32: 0.73 to 0.36 ms; bitpack k = 32: 3.59 to 1.14 ms). `joint_counts_cm` uses the cache; bitpack_rows and mm_count build their input per call and keep the strided read.

### Hashed MDLP pipeline against the wired honest null (honest_null_columns_backend)

Same block (24 permutations, 2 classes, 6 continuous columns, 8 for the wired paths which also carry 2 fixed-code columns), GTX 1050 Ti:

| rows | host kernel | wired device pipeline | hashed device path (`honest_null_columns_bycol_dev`) |
|---|---|---|---|
| 30000 | 17 ms | 18 ms | 211 ms |
| 100000 | 69 ms | 48 ms | 773 ms |

The hashed path is 12x to 16x slower than the wired device pipeline: its tree is walked by a host-driven DFS with one `perm_gain_hashed` launch per node test and a host MI per column. As a third placement it would never be chosen by the sweep, so it is not wired and not the default. Its caller would also need `y` and the seed in `_bycol_null_block`, which receives only already permuted labels. The `_mdlp_*` hashed functions stay as a kept variant. A fused one-launch tree walk is the only change that could turn the result; `root_decision_packed` (gld 76%) is used only inside this path, so its optimisation waits for that decision.

### mi_from_joint_counts_dev against the host function (parents `_cheap_mi_group_selection`, `batch_pair_mi_cuda_row_chunked`)

Plug-in MI of one joint table, GTX 1050 Ti, equal to the host at 1e-12:

| table | host njit | twin |
|---|---|---|
| 10 x 10 | 2.4 us | 576.5 us |
| 64 x 16 | 21.0 us | 429.3 us |
| 1024 x 64 | 1235 us | 1813 us |

A scalar statistic of a small table pays a launch, an upload and a sync (about 0.4 ms) that the host never has, so a standalone placement loses by 20x to 240x up to 64 x 16 and breaks even only near 65000 cells. Both parents already run their device form inside their own fused passes (`group_mi_block_gpu`, the row-chunked kernels), where this reduction is a step of the kernel, so the twin has no wiring site where it can win. The same reasoning covers the other scalar-of-a-table twins in the list (`mi_of_hist_dev`, `two_way_margins_dev`, `plugin_mi_dev`, `analytic_p_value_dev`, `entropy_chao_shen_dev`); their measurement is the first one still to be taken per function before any is declared a kept variant.

### Twins superseded by an entry that already sits in their parent

| twin | parent | what the parent already does |
|---|---|---|
| `linear_usability_keeps_dev` | `linear_usability_keeps` (`_binned_agg_linear_usability.py`) | the permutation work runs through `top_gains_auto` (entry `_binned_agg_top_gains_ktc`, device twin `top_gains_dev`); the remaining work of the function is the observed gains, the row subsample and the stopping rule on the host, which the twin function repeats unchanged. A whole-function twin adds only a second copy of that host code. |
| `joint_freqs_2var_dev` | `joint_entropy_2var` (`info_theory/_class_encoding.py`) | the fused `joint_entropy_2var` is already the KTC entry `joint_entropy_2var_backend`; `joint_freqs_2var` has no production caller outside the host `entropy(joint_freqs_2var(...))` form that the fused function replaced. |

### hsic_biased_columns_dev and bin_sum_count_masked_dev

`hsic_biased_columns_dev` (bitonic pairwise sort) against the wired device path `hsic_biased_columns_gpu` of `_hsic_gpu.py` (KTC entry `hsic_biased_backend`), same `lc`, double precision, equal to the host:

| m x k | host | wired device | twin |
|---|---|---|---|
| 500 x 32 | 16.9 ms | 12.7 ms | 43.5 ms |
| 1500 x 64 | 235.8 ms | 37.1 ms | 2255.8 ms |
| 3000 x 16 | 212.9 ms | 37.9 ms | 2860.1 ms |

The twin is 3.4x to 75x slower than the wired path and slower than the host from 1500 rows; not wired, not the default.

`bin_sum_count_masked_dev` (per-bin sum and count of one column), equal to `_bin_sum_count_masked_njit`:

| rows | host | twin from host arrays | twin on resident arrays |
|---|---|---|---|
| 100000 | 0.24 ms | 1.21 ms | 0.29 ms |
| 1000000 | 1.73 ms | 5.97 ms | 0.24 ms |
| 5000000 | 11.08 ms | 29.33 ms | 0.27 ms |

On resident columns the twin is 40x faster, from host arrays 2.6x to 5x slower (upload). Its parent `bin_moments_host` already has the whole-parent device form `bin_moments_gpu` (fused `cond_bin_moments`, resident matrix path, entry in `_conditional_bin_moments`), so the per-column primitive has no wiring site of its own.

### jmim_score_dev and segmented_sse_dev

`jmim_score_dev` (one candidate against its selected references, one launch with a block per reference) against the parent's batched device path `_jmim_scores_device` (`_orthogonal_jmim_fe.py`, fused batched joint entropies per reference) and the host loop `jmim_score`; 60 candidates, 40 references, 100000 rows, 10 bins, 2 classes, all three equal to 1e-9:

| host loop | parent device path | twin per candidate |
|---|---|---|
| 2459 ms | 88 ms | 1490 ms |

The parent's device path is 28x faster than the host and 17x faster than the twin; the twin's per-candidate upload and launch are what the batched path avoids. Not wired.

`segmented_sse_dev` is the twin of `_segmented_sse`, which `_hinge_basis_fe.py` keeps only as the full-lstsq reference that the forward-update scan `_hinge_cut_scan_njit` is pinned against (`test_segmented_sse_fwl_parity.py`); the production detection runs through `_hinge_cut_scan_njit` and the resident detectors (`_hinge_detect_gpu_resident*.py`). A twin of a reference-only function has no wiring site.

### pearson_columns_dev, masked_abs_spearman_many_dev, linear_normal_equations_dev

`pearson_columns_dev` against `_pearson_columns` (the BLAS form), equal to 1e-10, from host arrays: 5000 x 50 host 2.83 ms, twin 1.12 ms; 20000 x 200 host 36.5 ms, twin 16.3 ms; 100000 x 200 host 179.9 ms, twin 73.2 ms (2.2x to 2.5x). Its only host caller is `_dcor_proxy_columns`, whose whole parent form `dcor_proxy_columns_dev` already has the entry in `_orthogonal_meta_scorer_columns_ktc`; a separate inner entry would add a second dispatch layer under a parent that already dispatches, so the twin stays the building block of that parent twin.

`masked_abs_spearman_many_dev` is the twin of version 1 of the masked Spearman. `_eng_dedup_scan.py` runs version 2 (`masked_abs_spearman_presorted`) on the host and `masked_abs_spearman_device` (`_eng_dedup_spearman_gpu`, entry `use_device`) on the card; version 1 has no production caller.

`linear_normal_equations_dev` (one thread per row, atomics into the Gram matrix) against host BLAS `X.T @ X, X.T @ y`, equal to 1e-9:

| n x p | host BLAS | twin from host | twin on resident data |
|---|---|---|---|
| 100000 x 8 | 3.0 ms | 6.0 ms | 3.3 ms |
| 1000000 x 16 | 47.9 ms | 88.1 ms | 54.3 ms |
| 1000000 x 48 | 265.9 ms | 387.8 ms | 282.8 ms |

It does not beat the host even on resident data (FP64 runs at 1/32 of the single rate on this card, and the per-row atomics serialise); the wired linear-probe entry `_linear_probes_ktc` is the production path of that family.

## apply_bin_edges_dev: wired (KTC entry `apply_bin_edges_backend`)

Public `apply_bin_edges` now dispatches between `apply_bin_edges_host` (njit `_codes_from_edges_njit`) and `apply_bin_edges_dev`. The old numpy `searchsorted` form stays only in tests as the oracle.
Host njit against the numpy form, bit-equal codes: 1e6 rows x 10 bins 4.3 ms against 27.2 ms; 5e6 rows x 32 bins 27.2 ms against 219.7 ms.
KTC sweep (n = 500, 5000, 200000, 2000000): host, host, device, device, so both paths are chosen in different regions.

## rolling_stat_past_only_dev: not wired, duplicate of `_rolling_window_gpu`

Measured (rows 1e4 / 1e5 / 1e6 order): host 4.8 / 54.4 / 6283 ms; the already-wired `_rolling_window_gpu` 2.7 / 30.8 / 383 ms; this twin 3.3 / 37.7 / 406 ms. The wired path is faster at every size, so the twin stays as an unwired alternative and is not a default.

## scan_matrix_dev: not wired, duplicate of the wired `scan_matrix_device`

`scan_matrix_device` is already one of the four KTC variants of the column scan. Measured on float32, device-resident input (ms): 1e4 x 50 wired 0.84, twin 0.07; 2e5 x 64 1.26 / 1.28; 1e6 x 64 3.70 / 6.53; 1e6 x 200 9.99 / 43.21. Host input (upload counted): wired 1.04 / 14.95 / 71.2 / 221, twin 0.98 / 15.0 / 72.6 / 301, host njit 0.51 / 7.39 / 29.5 / 107.
The twin reads with stride k (block per column) and loses 4x at 200 columns, so it is not a variant to add; the host njit scan beats every device variant when the matrix starts on the host. Equality with the wired kernel holds in every case.

## relevance_from_dense_dev and densify_and_relevance_dev: reference-only

Both are single-column calls (one block). Host `_relevance_from_dense` against the twin with host input: 1e4 rows 0.04 / 0.59 ms; 1e6 rows x 10x2 cells 3.30 / 13.80 ms; 1e6 x 30x5 6.63 / 17.04 ms; 5e6 16.55 / 52.96 ms. `_densify_and_relevance_fused` against its twin: 1e4 0.04 / 0.76 ms; 1e6 2.19 / 4.39 ms; 5e6 14.90 / 26.59 ms. MI differences are 1e-19 or 0, and the dense codes are equal.
The host form wins at every size, and its callers are njit loops over candidates (`_batch_kernels`), which cannot call a device function. No wiring site exists, so both stay as reference twins.

## quantile_crossing_cuts_dev: measured 1.5-3x faster than host

Host `_quantile_crossing_cuts` / twin (ms, host input, outputs bit-equal): 1e5 x 10 bins 6.03 / 3.81; 1e6 x 10 35.4 / 20.7; 1e6 x 100 69.0 / 21.7; 5e6 x 100 321 / 207. The cuts are 61% of `_quantile_bin_njit` (1e6 x 10: 38.5 of 63.0 ms; 1e6 x 100: 65.4 of 113 ms; 5e6 x 100: 312 of 557 ms). Python call sites exist (`_modulus_perm_null`, `_orth_mi_null_max`), so a Python-level dispatcher is possible.

### quantile_crossing_cuts_dev: wired through `quantile_bin_auto` (KTC entry `quantile_bin_backend`)

`_quantile_bin_njit` calls `_quantile_crossing_cuts` inside numba, which cannot reach a device function, so the wiring is at the Python level: `quantile_bin_dev` takes the cut values from the device sort and assigns the bins with the new njit `_assign_by_cuts` (the same binary search the host uses, now shared by `_quantile_bin_njit` and the twin). It returns `None` for NaN, fewer than 8 rows per bin, or a run of equal values across a boundary, and the dispatcher then runs the host form; codes are bit-equal in every case (tests include tied and NaN columns). Call site: `_modulus_perm_null.residue_mi_per_perm`; the njit prange loops over columns (`_orth_mi_null_max`) already use every core per column and stay on the host form.
Measured end to end, host `_quantile_bin_njit` against `quantile_bin_auto` (ms): 2e5 x 10 bins 13.8 / 9.9; 1e6 x 10 66.2 / 55.6; 1e6 x 100 108.2 / 66.7; 5e6 x 100 630.7 / 443.6. KTC sweep (n = 5000, 50000, 200000, 1000000): host, host, device, device.

## _mutual_information_dev (`_target_transform_search_twin_gpu`): superseded, reference-only

The host `_target_transform_search._mutual_information` has no production caller any more: the proposer scores every column with the njit `_proposer_scores_njit` (host) or `proposer_scores_dev` (wired, KTC entry `target_transform_proposer_backend`), which do the binning and the MI in one pass. The single-pair device twin therefore has no site to be wired into; it stays beside its host oracle.

## lof_scores_dev: wired through `lof_scores` (KTC entry `lof_scores_backend`)

The host form was a dense numpy brute force with an `(n, n)` distance matrix (800 MB at n = 10000). It is now the njit `_lof_density_njit` (parallel over rows, k nearest others kept in a small sorted buffer, differences summed in double, no matrix), shared by `lof_scores_host` and `_lof_fit_reference_host`; the numpy form lives in `tests/feature_selection/gpu/test_lof_scores_backend_ktc.py` as the oracle (agreement within 1e-4 relative at the float32 criterion).
Measured (4-5 columns, k = 20; ms): old numpy / new host / device: 500 rows 7 / 6.2 / 2.8; 2000 129 / 9.3 / 6.5; 5000 900 / 55.5 / 25.0; 10000 3422 / 208 / 71; 30000 - / 1723 / 382. Host 14-16x faster than the old form; the device stays 2.5-4x ahead from 2000 rows.
KTC sweep (n = 300, 1000, 3000, 10000): host, host, device, device.

## sort_rows_global and sort_u64_rows_global: kept references of the tiled network

Bit-identical to `sort_rows` / `sort_u64_rows` (the tiled network in production) and to `cp.sort(axis=1)`. Rows x width, ms, tiled / global / `cp.sort`: 64 x 1024 0.41 / 2.14 / 0.57; 64 x 16384 5.84 / 15.5 / 7.74; 16 x 262144 42.9 / 96.6 / 35.5 (uint64 keys: 0.44 / 1.84 / 0.63, 5.04 / 15.5 / 5.72, 38.4 / 96.8 / 25.3). The tiled form is 2.2x to 5x faster than the global-stage form and ahead of `cp.sort` up to 16384 columns; at 262144 columns `cp.sort` is 1.2x to 1.5x ahead of the tiled network. The global forms stay as the references the tiled network is pinned against (keep-all-kernels rule), not production paths.

## _mdlp_oos_* twins and honest_validated_null_columns_fused_dev: not wired

The fused twin of `honest_validated_null_columns` (one launch per chunk, one block per permutation and column) against the host prange kernel, 3 continuous columns and one fixed column, P permutations: n = 5000, P = 24 host 7 ms, twin 55 ms; n = 30000 49 / 451 ms; n = 100000 196 / 7094 ms (8 launches). The mean plain null MI agrees (0.00027 / 0.00028 at 30000, 0.00010 / 0.00010 at 100000), but the twin draws its holdout from a counter hash, so its cuts differ from the host's numba-generator draw. The host is 8x to 36x faster, so the twin is not a placement of `honest_null_columns_backend`. The cut search of the OOS path already takes the device where it wins through `mdlp_oos_cuts` (`oos_mdlp_cuts_dev_hold`, explicit holdout, same cuts as the host); `oos_mdlp_cuts_dev`, `oos_dedupe_dev` and `oos_cuts_dev_if_tie_free` are the hash-holdout forms of that search.

## permutation_null_gain_dev: not wired

Host `_permutation_null_gain_njit` (prange over permutations, called from `_mdlp_validated_split`) against the twin, 2 classes: 2000 rows x 100 permutations host 1 ms, twin 3 ms; 20000 x 100 6 / 27 ms; 100000 x 100 39 / 136 ms; 100000 x 500 197 / 636 ms. Null-gain means agree (1.5e-3, 1.5e-4, 3e-5). The host is 3x to 3.5x faster at every size, so the twin has no placement where it wins.
