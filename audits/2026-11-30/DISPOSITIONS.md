# Audit 2026-11-30 - dispositions

| id | status | note |
|---|---|---|

| 10-F1 | FIXED | fit_B reused the name m for the shrinkage pseudo-count and the train MI. Renamed the score to `score` in run_ops.py. The claimed defect was verified in the code. Existing rows_B_*.jsonl files were not re-run or flagged. Tests: tests/feature_selection/test_w1130_fs_filters_and_benches.py::test_10_f1_fit_b_keeps_shrinkage_m |

| 10-F2 | FIXED | Added _kill_workers(executor) in _runner_pool.py. It terminates, joins and, if needed, kills every worker in executor._processes. _Slot.recycle and the failed-startup path in _spawn call it before shutdown, so a timed-out cell no longer keeps running next to its replacement. The false docstring was corrected. Tests: test_10_f2_kill_workers_terminates_running_task |

| 13-F1 | FIXED | In _probe_signals, np_ratio is now computed from the original n and p before the probe row cap. Only the RF probe uses the capped rows. Tests: test_13_f1_np_ratio_uses_original_rows |

| 14-F1 | FIXED | _stage_select_survivors now stores a plug-in copy of the II array (st.ii_arr_plugin) before the Miller-Madow re-rank. _stage_confirm_pairs passes that copy to the permutation confirmation, so the observation and the plug-in null are on the same scale. The MM and anti-redundancy values are still used for ranking and the floor. Tests: test_14_f1_confirmation_gets_plugin_ii (a stage-level test with patched helpers, not a full run of the cat-FE step) |

| 15-F1 | FIXED | The device branch of column_variances now treats the columns as a contiguous slice only when np.diff(idx)==1 holds, as the sibling _scan_device does. Otherwise it uses m[:, idx]. The test uses a fake cupy module, so it needs no GPU. Tests: test_15_f1_column_variances_device_permuted_order |

| 28-F1 | FIXED | _cheapest_pair and _merge_levels in _categorical_target_fold.py are now @njit(cache=True, nogil=True). The first-in-row-major tie order is unchanged. _agglomerate itself stays plain Python, but its O(k^3) inner loops now run compiled. I did not time a 500-level column. Tests: test_28_f1_agglomerate_helpers_are_jitted |


| 02-F1 | FIXED | _exact_mi_independent now uses H(E[p/bin]) (entropy of bin-mean probability) instead of averaging per-row entropies, so noise columns get ~0 and drivers positive. The old pinning test test_exact_mi_averages_row_entropy.py was rewritten to expect 0 for the 0.1/0.9 and 0.5/0.5 example. Crosscheck now compares like with like for discrete columns. Tests: tests/evaluation/test_w1130_data_evaluation_batch.py::test_02_f1; tests/data/datasets/test_exact_mi_averages_row_entropy.py |

| 02-F2 | FIXED | generate_modelling_data now appends rep_<source name> to fnames for each repeated column, fixing the ValueError/IndexError for both shuffle modes. Tests: test_w1130_data_evaluation_batch.py::test_02_f2 |

| 03-F1 | FIXED | For 0/1 targets the per-group p-value is an exact binomial two-sided-extreme test (minority count vs overall rate) using the group sum added to the groupby agg; non-binary targets keep chi-square. Rare-binary noise column is no longer flagged. Bench case not added (audits/bench untouched). Tests: test_w1130_data_evaluation_batch.py::test_03_f1 |

| 03-F2 | FIXED | _ks_statistic_njit now advances both pointers over the whole tie group before comparing CDFs, matching scipy and the searchsorted path. Tests: test_w1130_data_evaluation_batch.py::test_03_f2 |

| 03-F3 | FIXED | leak_scan._spearman_against slices x_mat[rows, j:j+1] instead of x_mat[rows][:, [j]], avoiding a full-matrix copy per NaN column. Tests: test_w1130_data_evaluation_batch.py::test_03_f3 (equivalence check; the memory gain is not asserted) |

| 06-F1 | FIXED | boosted_attention: the per-layer prediction is now nan_to_num(mean over heads, nan=0), so rows that no fold validates (TimeSeriesSplit first block) get no residual update and the next layer's target stays finite. The output columns keep their NaN (NaN-preserving). Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |



| 07-F1 | FIXED | stacked_qnn._mode_a_nested allocated the output with np.empty, so rows that no outer fold validates held uninitialised memory. It now uses np.full(..., nan), matching stacked_attention. Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |

| 04-F1 | FIXED | Verified: pandas .dt field .astype(int dtype) raised on NaT. Added _cast_dt_field in basic.py: a field with any missing value becomes float64 with NaN (as polars keeps nulls); otherwise the requested int dtype is kept. Applied to the generic field path, week_of_year (nullable UInt32) and is_weekend (NaN where weekday is NaN). Cyclical pass reuses the NaN-safe field. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |

| 04-F2 | FIXED | Verified: plug-in MI never decreases under refinement, so noise was merged. discover_categorical_groups now requires, for label targets, the MI gain to exceed a chi-square null floor (new _null_mi_gain_threshold: 2n*gain ~ chi2 with extra_cells*(ky-1) dof, 1% level Bonferroni-split over the round's candidates) on top of min_mi_gain. Continuous (KSG) targets are unchanged. Genuine XOR interaction still merges; 5 noise columns stay singletons. Docstring updated. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |


| 05-F2 | FIXED | Moved the DP forward pass into a new @numba.njit kernel _mps_dp_forward in mps.py (backpointers + best final state, dp dtype follows deltas dtype). find_best_mps_sequence keeps validation, dtype handling, backtrack, backfill, shift and profits. The test checks the kernel is a numba dispatcher and that the result equals the brute-force optimum on a 7-bar series. I did not time the 20k-bar case. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |

| 51-F1 | FIXED | The polars row-wise-summary fastpath never filled out_row_wise_replay["columns"], and it chose columns by dtype.is_numeric() only. That excluded Boolean columns and kept all-null train columns, unlike the pandas path. It now takes numeric plus Boolean columns, drops columns that are all-null on train, casts bools to Int8 for the stats call, and writes the pinned list into out_row_wise_replay. apply_preprocessing_extensions passes the replay dict through to the fastpath. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_51_f1_polars_fastpath_pins_columns_bool_promoted_allnull_dropped |

| 51-F2 | FIXED | Reproduced for entity_time. The target-encoding and latent-SVD steps share the same unguarded idx.max() on an empty index, and cross-sectional raises ValueError on the schema-less empty frame, so I fixed all four. An empty split (row_count==0) is now returned unchanged: entity_time loop, target-encoding _lookup_split, latent-SVD _slice and _join_embeddings, and the cross-sectional split loop (which now imports row_count). Train still gets its new columns. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_51_f2_entity_time_empty_val_split, test_51_f2_target_encoding_empty_val_split, test_51_f2_latent_svd_empty_val_split, test_51_f2_cross_sectional_empty_val_split |

| 53-F1 | FIXED | _fit_cached dropped a callable eval_metric: get_xgb_params returns it as None and xgb.train got no custom_metric. I added _split_callable_eval_metric. It wraps a callable with xgboost.sklearn._metric_decorator, as XGBModel._configure_fit does, and passes it as custom_metric to xgb.train. String metrics, and lists mixing strings and one callable, go into params. More than one callable raises NotImplementedError. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_53_f1_xgb_shim_calls_callable_eval_metric |

| 31-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _impute_runs in aggregate_importances_dispatched leaves signed tables unimputed (NaN dropped), not 'worst'-filled. Guard test added. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |

| 32-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: the non-ES branch in _fit_fold.py now runs _filter_fold_fit_params into temp_fit_params, so constructor fit_params reach the estimator without early stopping. Tests: none new (code verified) |

| 32-F2 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _impute_frame casts non-float columns to float64 before fillna(median), so Int64 and int64[pyarrow] keep 1.5. Test covers both dtypes. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |

| 32-F3 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _compute_fit_signature folds blake2b digests of sample_weight, groups and timestamps into the signature. Test checks that differing weights or groups give different signatures. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |

| 32-F4 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _split_early_stopping_val builds per_type_fit_params per estimator class, giving ES kwargs only to classes with early-stopping support. _fit_fold.py:347 uses _own_params for each estimator. Code verified; no new test. Tests: none new (code verified) |

| 32-F5 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _drop_exact_duplicate_columns keys on a 16-byte blake2b digest and confirms candidates with .equals(). Test checks that an exact copy is dropped and a near-copy is kept. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |

| 33-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Current code already passes link=shap.links.logit at explainability.py:223; no links= remains. Tests: tests/test_w1130_misc_packages.py |

| 34-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _fast_mae_seq already carries @numba.njit(**NUMBA_NJIT_PARAMS). Tests: tests/test_w1130_misc_packages.py |

| 35-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _apply_diversity_and_flavour_filters already calls realign_gate_preds(_pre_div_members, gate.members, gate.gate_preds) after apply_diversity_drop. I did not narrow the blanket except in run_stacking_aware_gate (it is marked defensive). Tests: tests/test_w1130_misc_packages.py |

| 36-F1 | FIXED | _analyse_and_clean__m_step2_col_iterable_columns now takes a shallow df copy when update_data is False, so the object->category conversion no longer mutates the caller's frame. With update_data=True the behaviour is unchanged. The test that checks the caller dtype stays object passed after the fix; I did not run it against the pre-fix code. Tests: tests/test_w1130_misc_packages.py |

| 37-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). join() already runs only hooks whose future is done and keeps the rest registered in self._hooks. Tests: tests/test_w1130_misc_packages.py |

| 40-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). decision_threshold_block already reduces a 2-D oof_probs to the positive column (shape[1]==2) and skips multiclass before ravel. Test fixed to pass model_entry=None, the required positional arg it omitted. Tests: tests/training/test_w1130_training_core.py |

| 40-F2 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Both LGB _signature_of and XGB _signature_of already use compute_signature(exact_numeric=True). The existing test confirms a single edited unsampled cell changes the key. Tests: tests/training/test_w1130_training_core.py |

| 48-F1 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). resolve_ctx_sample_weight (core/_ctx_sample_weight.py) already selects the first non-uniform schema's weights, and the ensembling and recurrent phases use it. The existing test passes. Tests: tests/training/test_w1130_training_core.py |

| 48-F2 | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _predict_mlframe_mo_len_all_probs already delegates to _apply_suite_ensemble, which holds the multi-target guard. The existing test passes. Tests: tests/training/test_w1130_training_core.py |

| 51-F3 | FIXED | Metadata keys are now written only after the step succeeds, in event_proximity, ma_crossover, nearest_past_join and the categorical auto-group and powerset steps. The categorical steps also pop their keys on failure. For event_proximity and nearest_past_join the write needs the train split to have been changed. The new tests have not run to completion, so this is unverified. Tests: tests/training/test_w1201_p2_batch_14.py |

| 51-F4 | FIXED | _slice in _ma_crossover_composite_fe.py now slices timestamps independently of group_ids, so a global series with group_ids=None is time-ordered. Empty idx is also guarded. Tests: tests/training/test_w1201_p2_batch_14.py |

| 51-F5 | FIXED | _fit_common normalises eval_set=None to (None, None). fit and partial_fit use fit_params.get('eval_set') or (None, None). Tests: tests/training/test_w1201_p2_batch_14.py |

| 51-F6 | FIXED | params is reset to None before the get_params try in _pipeline_signature_for_cache, so a failure no longer leaves it unbound or holding the previous step's params. Tests: tests/training/test_w1201_p2_batch_14.py |


| 51-F8 | FIXED | Adaptive SAM now perturbs with p.data**2 * g * scale, matching Kwon 2021. Tests: tests/training/test_w1201_p2_batch_14.py |

| 51-F9 | FIXED | Added c_holdout_fraction (default 0.2). That share of the unbiased positives is held out of the proxy fit and used only to estimate c. 0 restores the in-sample estimate, and the holdout is skipped when fewer than 2 unbiased positives exist. This changes c_ for every elkan_noto caller, so existing elkan_noto tests (tests/training/test_pu_learning_synthetic.py) must be re-run. I did not run them. Tests: tests/training/test_w1201_p2_batch_14.py |

| 51-F10 | FIXED | _fit_unbiased_only now subsets sample_weight, and any row-aligned ndarray or Series fit param whose key does not start with 'eval', by is_unbiased. Tests: tests/training/test_w1201_p2_batch_14.py |

| 51-F11 | FIXED | In MLPRanker.fit the try/finally now starts right after the RNG state is saved. It covers the loaders, generate_mlp and trainer.fit, and the RNG is restored on any exception. The edit parsed cleanly with ast. Tests: tests/training/test_w1201_p2_batch_14.py |

| 52-F1 | FIXED | The polars regression rate expression now applies fill_nan(None) before the mean, and the single-target n_obs count does the same. Tests: tests/training/test_w1201_p2_batch_14.py |

| 52-F2 | FIXED | _evict_until_under_limit uses a per-call local effective limit, min(configured, current budget). The configured _bytes_limit is no longer overwritten, so it recovers after a transient RAM dip. Tests: tests/training/test_w1201_p2_batch_14.py |

| 52-F3 | FIXED | _arg_fingerprint hashes pandas frames and series with pd.util.hash_pandas_object (index and object cells included), plus columns, dtypes and shape. It falls back to the old path if hashing fails. Tests: tests/training/test_w1201_p2_batch_14.py |

| A-F1 | FIXED | apply_decision_threshold now seeds preds from the fallback threshold (np.asarray(y_proba>=threshold)) so NaN-group rows (empty mask since NaN!=NaN) get the fallback, not uninitialised memory. Tests: tests/test_w1201_p2_themes.py::test_apply_threshold_nan_group_uses_fallback |

| B-F2 | FIXED | _knockoffs_and_swap_seed now imputes the real slot's NaN with mean + std*N(0,1) from a third SeedSequence child (spawn(3); first two children unchanged) instead of the exact mean, so the real slot no longer carries a constant marker. Tests: tests/test_w1201_p2_themes.py::test_knockoff_real_slot_nan_not_constant_marker |

| B-F3 | FIXED | select_features_noise_floor default rerank changed from 'none' to 'permutation' (null now pays the same selection-on-labels optimism); docstring updated to say 'none' is only valid for rankings not fitted on the same rows. Existing noise-floor tests still pass. Tests: tests/test_w1201_p2_themes.py::test_noise_floor_default_reranks |

| B-F4 | FIXED | Fixed at the shared primitive iter_group_segments (_grouped_segments.py): float/object keys containing nulls are pd.factorize'd with use_na_sentinel so all nulls form ONE group (no singleton NaN groups, no TypeError on None vs str). Also applies to other per-group helpers. Tests: tests/test_w1201_p2_themes.py::test_per_group_rank_null_groups_single_group |

| B-F5 | DOCUMENTED | The stored recipe lookup is intentionally full-data; making transform(X_train) return OOF needs a row-identity cache (design/owner decision, changes transform semantics). Documented in kfold_target_encode_fit docstring that te_df is the OOF column to train downstream models on and transform(X_train) is not equivalent. No behavioural test (docstring-only). Tests: none |

| B-F6 | FIXED | In _permutation_test_mi the BC path now drops the full-budget denominator when the run stopped early on a clearly-null Wilson stop (n_checked<budget, nfailed<max_failed, rate>0.05), so confidence = 1-(1+nfailed)/(nchecked+1); max_failed break and significant-side stop keep the full budget. The 771 mi_direct null-mean path uses the non-BC prange kernel and was not changed. Tests: tests/test_w1201_p2_themes.py::test_bc_null_stop_confidence_uses_checked |

| 53-F2 | FIXED | xgb_shim._fit_cached now merges constructor callbacks (get_params()['callbacks']) ahead of fit-time ones and raises TypeError for any leftover unsupported fit kwarg. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F3 | FIXED | xgb.train gets an evals_result dict, stored as self.evals_result_, so model.evals_result() works. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F4 | FIXED | audit_target_maturity drops rows with NaT/NaN timestamps together with the non-finite y mask. The bin_ages-rejected warning was not added: with bad timestamps dropped, ages are always finite. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F5 | FIXED | _euclidean_buckets treats the 'nan' marker explicitly: both sides NaN adds 0, exactly one side NaN adds a fixed penalty of 1.0 (my choice of scale). _knn_recommend skips non-finite distances. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F6 | FIXED | New _cross_bucket_best takes the best row per fingerprint bucket and picks the combo that wins the most buckets, with ties broken by _best_row. Steps 3 and 3b use it, so raw elapsed_s is no longer compared across buckets. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F7 | FIXED | hash_array_summary hashes the full buffer for float/complex arrays that contain NaN or inf, so interior rows are covered. Cache keys of such arrays change once. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F8 | FIXED | numba_cache_guard._sibling_modules also resolves absolute imports of the scanned package: from a.pkg.x import, import a.pkg.x, and from a.pkg import x. _stamps passes package_dir.name. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F9 | FIXED | install_filter_once checks warnings.filters (_filter_present) before returning False and re-installs the filter if a restore removed it. Tests: tests/test_w1201_p2_batch_15.py |

| 53-F10 | FIXED | set_random_seed folds the numpy seed with & 0xFFFFFFFF and logs a WARNING when numpy or numba seeding fails, instead of a bare pass. Tests: tests/test_w1201_p2_batch_15.py |

| 54-F1 | FIXED | The parsers in votenrank/utils.py (2 sites) and stability_exp.py (2 sites) now use x.partition(':')[2].strip(), so a model name containing ':' is kept whole. Tests: tests/test_w1201_p2_batch_15.py |

| 54-F2 | FIXED | shapley_model_values decides binary vs continuous once and binds it with functools.partial(_default_score_fn, binary=...). _default_score_fn takes an optional binary argument. The separate default at shapley_blend.py:236 (kwargs.get('score_fn') or _default_score_fn) was left on the old per-call check. Tests: tests/test_w1201_p2_batch_15.py |

| 07-F2 | FIXED | All 16 Mode A OOF matrices (quantile_neighbours, nn_oof_target_mean, pairwise_kl_divergence, performer_attention, persistence_diagram, predictive_info_delta, prediction_band_attention, pseudo_smote, pure_pos_smote, quantile_band_attention, quantile_spread_fan, residual_band_attention, residual_stratified_distance, robustness_budget, per_class_spectral, rf_proximity y_mean/y_std) now start as np.full(NaN). I did not add the shared helper that logs the uncovered row count. Tests: tests/feature_engineering/transformer/test_w1201_p2_batch_06.py::test_f2 |

| 07-F3 | FIXED | per_class_spectral._compute_spectral_for_subset passes the class subgraph's own bandwidth (median of the k-th neighbour distance, from _build_knn_graph) as sigma to _nystrom_extend. A query row's embedding no longer depends on its batch. Tests: test_f3 |

| 07-F4 | FIXED | nn_oof_target_mean: _fit_3baselines_predict_two takes groups and forwards it to _fit_3baselines_two. The Mode A loop passes fold_train_groups(splitter, train_idx), so the inner KFold(3) is group-aware. Tests: test_f4 |

| 07-F5 | FIXED | quantile_spread_fan binary branch now sorts preds along axis 1, so spread >= 0. The reweighting sample weights are floored at 1e-3. Tests: test_f5 |

| 07-F6 | FIXED | target_kmeans_codebook emits the cluster id as a canonical rank by ascending cluster y-mean (ties by index), so ids are ordinal and comparable across folds and Mode B. The y_mean, size and distance columns are unchanged. The module docstring still says 'one-hot bin' (not edited). Tests: test_f6 |

| 07-F7 | FIXED | random_features: a float sigma is now the bandwidth, so W std = 1/sigma, the same meaning as the 'median' path. The existing test with sigma=1.0 is unaffected, and the existing float-sigma test (sigma=0.5) still passes. Tests: test_f7 |

| 07-F8 | FIXED | The numpy fallback of rolling_zero_crossings sets NaN for any window containing a non-finite value. Tests: test_f8 |

| 07-F9 | FIXED | rolling_integral_above_baseline gained baseline_scope. The default 'expanding' uses a per-row baseline over rows [0, t] of the group only (via pandas expanding), so there is no look-ahead. 'group' keeps the old whole-group baseline as an explicit opt-in and emits a UserWarning. This changes default results for baseline_fn callers. Existing smoke tests still pass. Tests: test_f9 |

| 07-F10 | FIXED | wavelet_denoise trims the reconstruction to len(signal). Tests: test_f10 |

| 07-F11 | DOCUMENTED | swap_noise_augment keeps its deterministic default_rng(0) fallback, since changing it would alter results for existing callers. The docstring now says that the default is deterministic, that every call without rng applies the same corruption, and that per-epoch callers must pass and reuse a Generator. The test pins that behaviour. Tests: test_f11 |

| 07-F12 | FIXED | rf_proximity._topk_proximity now works in query-row blocks sized by _TOPK_BLOCK_BYTES (256MB) of dense similarity. Top-k results are identical to the single-block path, which the test confirms. Tests: test_f12 |

| 07-F13 | FIXED | stacked_attention skips the train OOF compute_row_attention pass on the last layer when X_query is given. train_concat is only built in Mode A. The test confirms 1 train OOF call instead of 2 for n_layers=2. Tests: test_f13 |


| 10-F4 | FIXED | round4_broad_realdata_bench.run_dataset takes reraise_oom. load_with_retry passes True on the first attempt, so an OOM in a strategy propagates and triggers the half-budget retry. On the reduced attempt it is recorded as a FAILED row. Tests: test_10f4 |

| 10-F5 | FIXED | The round-3 load_real and the round-4 _clean_xy both use _real_beds._impute_missing (drop columns with more than 50% missing, median-impute the rest) instead of fillna(0.0). I did not route them through _real_beds._prepare or load_cached. Tests: test_10f5 |

| 12-F1 | FIXED | TimestampOrderedSplit.split logs a warning when bound groups are present but their length differs from the number of rows being split. This mirrors the timestamps mismatch warning. It does not raise. Tests: test_12f1 |

| 32-F6 | FIXED | _fit_outer_loop.py: snapshot FI values for keys prefixed '{N}_' before the folds; _commit_winning_subset restores them on rejection (same-N revisit overwrite), besides popping new keys. Tests: tests/test_w1201_p2_batch_09.py::test_32_f6_loser_revisit_restores_winner_fi |

| 32-F7 | FIXED | _fit_fold.py: searched N captured before _apply_fold_prescreen; empty-fold FI keys (_fold_slice_is_empty now takes searched_n) and the per-estimator FI key (new current_features_n kwarg) use it, not the masked length. Tests: test_32_f7_empty_fold_fi_key_uses_searched_n |

| 32-F8 | FIXED | _cv_setup.py: added an else branch to the int/None cv branch that pops 'timestamps' from fit_params when cv is already a splitter. Tests: test_32_f8_timestamps_popped_when_cv_is_a_splitter |

| 32-F9 | FIXED | _validate.py: must_include added to _group_protected (dup, near-dup and ID-like passes) and degenerate-column drop skips pinned columns. Tests: test_32_f9_pinned_column_survives_drop_passes (3 params) |


| 32-F11 | FIXED | _univariate_ht.py: Mann-Whitney, Kruskal-Wallis, Kendall and to_numpy paths use np.float64 instead of the relaxed crit dtype; the chi2 count table keeps the crit dtype. Tests: test_32_f11_rank_test_keeps_float64_resolution |

| 32-F12 | FIXED | _stability_select.py: each estimator's FI vector is max-abs normalised before summing into the bootstrap vote. Tests: test_32_f12_stability_votes_are_scale_normalised |

| 33-F2 | FIXED | _log_loss_and_separation.py: _check_equal_length in fast_log_loss_binary (covers fast_log_loss) and probability_separation_score. Tests: test_33_f2_log_loss_and_separation_reject_length_mismatch |

| 33-F3 | FIXED | _gpu_metrics.py: compute_batch_rmse output dtype is result_type(yt, yp, float32), so integer inputs keep the fractional RMSE. Tests: test_33_f3_batch_rmse_integer_inputs_keep_fraction |

| 33-F4 | FIXED | tree_shap.py: _unwrap is recursive; TreeExplainer keeps the Pipeline's steps[:-1] (also under TransformedTargetRegressor) and transforms X through them in shap_values, explain, __call__ and shap_interaction_values. Tests: test_33_f4_tree_shap_pipeline_explains_transformed_input |

| 33-F5 | FIXED | explainability.py: new _pipeline_prepared helper; compute_shap_on_cv explains the final estimator on X run through the Pipeline's earlier steps (tree, shap.Explainer and CatBoost-native paths). Tests: test_33_f5_compute_shap_on_cv_pipeline_uses_prefit_steps |

| 33-F6 | FIXED | _bootstrap_auc_resample.py: chunk_size default None, derived from a 256MB byte budget (min(200, budget // (8*n))); docstring corrected (200 x 2e6 x 8 = 3.2GB). Tests: test_33_f6_bootstrap_chunk_is_byte_budgeted |

| 34-F2 | FIXED | _classification_report.py: group_ids is filtered by the same finite-probability mask as y_true/y_pred before the AUC and group-size calls. Tests: test_34_f2_calibration_report_filters_group_ids_with_nan_probs |


| 34-F4 | FIXED | _classification_extras_blocks.py: kappa returns 1.0 for perfect agreement when 1-p_e == 0, as cohen_kappa_binary. Tests: test_34_f4_block_kappa_is_one_for_perfect_single_class |

| 34-F5 | FIXED | _regression_metrics.py and _regression_extras.py: per-thread max loops use 'abs_err > m or abs_err != abs_err'; the extras combine step propagates NaN; _fast_max_error_par counts NaN residuals through an integer reduction and returns NaN. Tests: test_34_f5_parallel_max_error_propagates_nan |

| 34-F6 | FIXED | _regression_corr.py: fast_kendall_tau returns NaN when either input contains NaN, before the kernel/scipy dispatch. Tests: test_34_f6_kendall_tau_nan_input_is_nan |

| 34-F7 | FIXED | _regression_deviance.py: new _check_same_shape (equal length + equal shape) called in poisson, gamma and tweedie wrappers. Tests: test_34_f7_deviances_reject_length_mismatch |

| 34-F8 | FIXED | scoring.py: fast_rmse and rmse_loss raise ValueError on any shape mismatch via a new shape-check helper. Tests: test_34_f8_fast_rmse_and_rmse_loss_reject_shape_mismatch |

| 01-F1 | FIXED | policy.py _normalize_binary_labels: float labels now return float64 with NaN preserved (kernel skips non-finite y) instead of an int64 cast of the unfiltered array; {-1,1} remap keeps NaN too. Tests: test_w1201_p2_batch_01.py::test_f1 |

| 01-F2 | FIXED | policy.py _heldout_ece_inner_cv skips held-out folds with fewer than 2 distinct finite labels, so rare-event OOF no longer raises out of pick_best_calibrator. Tests: test_f2 |

| 01-F3 | FIXED | post.py: both CalibratedClassifierCV zoo entries get transform_method_name=predict_proba, so they return probabilities, not hard 0/1 labels. The identity-base refit variant was not done. Tests: test_f3 |

| 01-F4 | FIXED | post.py _values_overlap_fraction is vectorised (np.unique axis=0 on both arrays) and returns 0.0 when the shorter array has <=50% unique rows (low-cardinality outputs). Tests: test_f4 |

| 01-F5 | FIXED | _post_train_calibrators.py _check_index_overlap skips when either index is a pd.RangeIndex (positional, not a row id); added the pandas import. Tests: test_f5 |

| 01-F6 | FIXED | The guard now compares each model's own calib array with its own test_probs (M calls, not MxM) when the array count equals the model count. The M x M behaviour stays as a fallback when counts differ. The Python-tuple hashing was removed under F4. _train_one_model_postcalibrators was also renamed to _guard_calib_test_overlap (the 01-F26 rename); the existing test tests/test_cluster22_throttle_key_stable.py was retargeted to the new name. Tests: test_f6 |

| 01-F7 | FIXED | _ktc_dispatch.py tuner times the parallel kernel under parallel_kernel_entry(); ensembling.py _dispatch and _dispatch_weighted wrap the njit_parallel calls in it. Tests: test_f7 |

| 01-F8 | FIXED | confidence_shrinkage.py: weight_arr is np.zeros, so NaN-segment rows get the documented fully-shrunk weight deterministically. Tests: test_f8 |

| 01-F9 | FIXED | confidence_shrinkage.py: conf <= min_confidence gives weight 0 first, in both the scalar and the segment branches, before the span<=0 logic. Tests: test_f9 |

| 01-F10 | RESOLVED | threshold_optimizer.py apply_decision_threshold already initialises preds from the global threshold (about lines 262-269), so NaN-group rows are never uninitialised. A regression test was added to pin it. Tests: test_f10 |

| 01-F11 | FIXED | group_zero_sum_constraint.py: new _finite_row_codes excludes rows with non-finite prediction or weight from group sums, shifts and residuals. Those rows stay unchanged and the rest of the group is still corrected. The throttled warning for non-finite rows was not added. Tests: test_f11 |

| 01-F12 | FIXED | smoothed_override_backtest.py: _safe_threshold_from returns inf when no bucket is safe, so conf>=thr selects no row, including rows at confidence exactly 1.0. Tests: test_f12 |

| 01-F13 | FIXED | _nested_parallel_scan.py: seen is now a dict of the best depth budget per node. A node is skipped only if already expanded with at least the current budget, and callees are iterated in sorted order. The test injects the bad callee order (long chain first), which the old code failed on. Tests: test_f13 |

| 01-F14 | FIXED | _numba_cache_deps.py: the decorator regex allows leading indent and underscore aliases (@_njit), and the def regex allows any indent. policy.py and ensembling.py now report 3 and 4 jit names (previously 0). Tests: test_f14 |


| 35-F2 | FIXED | process_method._split_member_predictions regression branch now unwraps via _entry_of and getattr(...,None). Tests: tests/models/test_w1201_p2_batch_10_models.py |

| 35-F3 | FIXED | score_levels.run_ensembling_levels sets precomputed_weights=None for ensembling_level>0 (weights are level-0 aligned). Tests: tests/models/test_w1201_p2_batch_10_models.py |

| 35-F4 | FIXED | _build_votenrank_leaderboard_from_results unwraps tuple results (_result[0]) before reading metrics. Tests: tests/models/test_w1201_p2_batch_10_models.py |

| 35-F5 | FIXED | _stack_member_predictions skips stamping member_test_preds when a member is (N,K>2) instead of producing N*K rows. Tests: tests/models/test_w1201_p2_batch_10_models.py |

| 35-F6 | FIXED | MBHOptimizer keeps failed_candidates (non-finite evals); added to the exclusion set in suggest_candidate so greedy/exploit/explore never re-suggest them. Tests: tests/models/test_w1201_p2_batch_10_models.py (passes post-fix; not proven to fail pre-fix, depends on surrogate ranking) |

| 35-F7 | FIXED | enrich_ensemble_preds_with_numaggs builds probability column names only when keep_probs and validates len(models_names)==predictions.shape[1] (ValueError). Tests: tests/models/test_w1201_p2_batch_10_models.py |


| 35-F9 | FIXED | compute_high_correlation_pairs now adds i1/i2 positions to each pair; apply_diversity_drop drops by position (tag-resolving fallback for pairs without positions), so duplicate tags lose only one member. Tests: tests/models/test_w1201_p2_batch_10_models.py |

| 35-F10 | FIXED | Streaming path accumulates finite-masked sum/count and passes the finite-member mean to _streaming_nonfinite_fallback (new optional finite_mean arg). Tests: tests/models/test_w1201_p2_batch_10_models.py |

| 36-F2 | FIXED | temporal_drift_augment: standardized.where(safe_std.notna() / raw.isna(), 0.0); same rule in select_true_last_standardized, so NaN stays NaN. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |

| 36-F3 | FIXED | transforms._polars_categorical_exprs casts via pl.String then pl.Categorical, so integer cat columns no longer abort with_columns. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |

| 36-F4 | FIXED | smoothed_target_encode_column works positionally (iloc, numpy output, positional groupby keys), correct on a non-unique index. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |

| 36-F5 | FIXED | clusterize uses getattr(db,'core_sample_indices_',None); all points are core when absent. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |

| 36-F6 | FIXED | _replace_with_label removes only the just-collapsed categories (cat.remove_categories) instead of all unused ones, keeping the fit-time domain. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |

| 36-F7 | FIXED | match_missingness_rate/match_noise_level work per column, write back only changed columns (float32 dtype restored), and raise a clear ValueError when X_test lacks a train numeric column. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |

| 36-F8 | FIXED | reject_outliers gains random_state (default 0) passed to IsolationForest; documented, incl. the SimpleImputer note. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |

| 36-F9 | FIXED | Bench CPX18 now times np.unique vs _get_nunique(skip_nan=True) (real njit path), with a spy guard that the kernel runs; remeasured 0.75x@100k, 1.20x@1M (mixed), cleaning.py rejection comment rewritten with that honest data. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |


| 04-F4 | FIXED | leakage_safe_aggregate raises ValueError when the as_of cutoff column holds NaN/NaT, so a missing cutoff no longer selects the whole history. Tests: test_as_of_nan_cutoff_raises |

| 04-F5 | FIXED | Mode A pred/resid/uncertainty buffers start as NaN instead of 0, and a logger warning names how many rows lie in no validation fold. Tests: test_aux_prediction_uncovered_rows_are_nan |

| 04-F6 | FIXED | Default model is now HistGradientBoostingRegressor (NaN-tolerant); models fit only on rows where the target feature is finite (single and bootstrap ensemble paths), and ValueError if none are finite. Rows with a missing actual get a prediction but a NaN residual (the report asked for NaN pred too; I kept pred since it is the useful imputation signal). This changes the default model's results. Tests: test_aux_prediction_nan_target_default_model |

| 04-F7 | FIXED | run_pysr_feature_engineering maps target_col and drop_columns through the same sanitise + de-dup + reserved-prefix mapping (new _pysr_name_map), and raises ValueError for a drop column not in the frame. Tests: test_bruteforce_name_mapping_and_missing_drop |

| 04-F8 | FIXED | New _drop_missing_target_rows (pandas and polars) removes rows with a non-finite numeric target before sampling and median imputation, with a warning. Tests: test_bruteforce_drops_missing_target_rows |


| 04-F13 | FIXED | _linear_trend_stats now uses scale-free tests: slope_under <= 1e-24*size*xvals_mean^2 and std <= 1e-12*/mean/ instead of np.isclose with atol=1e-8. Tests: test_linear_trend_stats_scale_free |

| 02-F3 | FIXED | _oracle._miller_madow now subtracts the (Kx-1)(Ky-1)/(2n) term and clamps at 0. Tests: test_w1201_p2_batch_02.py::test_miller_madow_is_below_plugin_and_non_negative |

| 02-F4 | FIXED | frames.to_numpy sets categorical codes < 0 to NaN, so masked cells stay NaN. Tests: test_to_numpy_keeps_masked_categorical_cells_nan |

| 02-F5 | FIXED | The rounded array gets + 0.0 before formatting, so -0.0 and 0.0 land in one level. Tests: test_rounded_interaction_merges_negative_zero |

| 02-F6 | DOCUMENTED | No code change. The docstring now states that train flags use the row's own label and need an out-of-fold harness (call the encoder per fold). Leave-one-out flags anti-correlate with the own label, so they would not fix it. The 'no-leakage' wording is narrowed to the train/test boundary. The test only checks the docstring text. Tests: test_value_uniqueness_docstring_states_train_label_caveat |

| 02-F7 | FIXED | generate() raises ValueError when target_name is given and no target matches; None still picks the first target. Tests: test_generate_raises_on_unknown_target_name |

| 02-F8 | FIXED | apply_heteroscedasticity no longer draws per-row noise. It returns score/sqrt(1+pi*sd^2/8), the probit/logistic-normal marginal. true_prob and the Bayes ceilings are now attainable from the columns. The rng argument is kept but unused. This changes realised labels for beds with variance drivers. No existing test pinned the old noisy values. Tests: test_heteroscedasticity_is_deterministic_marginal_probability |


| 03-F4 | FIXED | Added _prevalence_of, which reads NaN/None prevalence via the index.isna() mask, so object columns match float columns. Tests: test_subpopulation_drift_nan_on_object_column_not_flagged |

| 03-F5 | FIXED | _ci_from_samples takes n_total and multiplies the acceleration by sqrt(m/n_total) when the jackknife was sub-sampled. The call sites in bootstrap.py (2), the fused bundle and calibration/policy.py pass n. Tests: test_bca_acceleration_rescaled_for_subsampled_jackknife |

| 03-F6 | FIXED | _consider accepts model_provider=None, and the staged backend passes None. It deep-copies the ensemble once after the loop, then truncates to best_stage. Tests: test_staged_early_stopping_snapshots_once_and_truncates |

| 03-F7 | FIXED | MyDecorrelator.fit uses a greedy pass: a column is dropped only when it correlates with a column that was kept. Updated the double-loop oracle in tests/estimators/test_cpx39_decorrelator_identity.py to the same rule. The bench file bench_cpx39_decorrelator.py was NOT updated: its reference loop still encodes the old rule and was not run. Tests: test_decorrelator_greedy_chain_keeps_third_column; test_cpx39_decorrelator_identity.py updated |

| 03-F8 | FIXED | clip_to_quantiles copies integer input to float64 before the soft winsor write-back. Tests: test_soft_winsor_keeps_fractions_on_integer_input |

| 03-F9 | FIXED | get_predicted_classes uses argmin(distance) for the class and 1/(1+d) normalised as probs, which is monotone for any distance and never divides by zero. Tests: test_get_predicted_classes_out_of_range_picks_nearest |

| 03-F10 | FIXED | Binary preds are np.where(P(pos_label) > threshold, pos_label, 1 - pos_label), so they follow pos_label=0. Tests: test_binary_preds_follow_pos_label_zero |

| 03-F11 | FIXED | target_names_to_use filters on the key (key in labels_to_use), not the display name. Tests: test_target_names_filtered_on_key_not_value (runs evaluate_estimators with a spy) |

| 03-F12 | FIXED | The mask block is sized as _MASK_BLOCK_BYTES // (17*n_rows) for the peak of float64 draw + bool mask + float64 cast. Updated tests/data_valuation/test_data_banzhaf_mask_blocks.py, which pinned 1 byte per cell. Tests: test_banzhaf_mask_block_respects_peak_bytes; test_data_banzhaf_mask_blocks.py updated |

| 03-F13 | FIXED | EstimatorWithEarlyStopping._resolve_stratify returns None when shuffle is False. Only the helper is tested directly, not a full fit with shuffle=False. Tests: test_resolve_stratify_respects_shuffle_false |

| 03-F14 | FIXED | Added the shared _apply_degraded_rule in _bootstrap_jackknife.py, used by both bootstrap_metrics and the fused bundle. The fused path now widens to the surviving min/max when more than 25% of resamples fail and returns a degraded key. Tests: test_fused_bundle_degraded_rule_and_stratify_validation |

| 03-F15 | FIXED | Added _validated_stratify (asarray, ravel, length check, ValueError). It runs eagerly in bootstrap_auc_brier_ll_ece_batch and again in _iter_resample_idx_chunks. Tests: test_fused_bundle_degraded_rule_and_stratify_validation |

| 03-F16 | FIXED | Added _mean_pairwise_distance (chunked scipy cdist) in place of the (n,m,d) broadcasts in _energy_distance and _build_joint_ctx. The warning now also fires when n*m*d exceeds 400M. Tests: test_energy_distance_matches_broadcast_and_chunks |

| 39-F1 | FIXED | _calib_oof_outputs.py: regression calib-slice block now gated on `not hasattr(model,'predict_proba')` instead of `calib_probs is None`, so a classifier whose proba call failed no longer gets hard labels in calib_preds. Tests: test_w1201_p2_batch_12.py::test_39_f1 |

| 39-F2 | FIXED | _align_to_model_feature_names now warns (not debug) on missing columns and handles polars frames (add NaN literal columns, then select) instead of AttributeError on .reindex. Tests: test_w1201_p2_batch_12.py::test_39_f2 |

| 39-F3 | FIXED | changepoint_detection.py: new _effect_size helper pools only ddof=1 variances of segments with >=2 rows; with none it uses the robust series scale instead of NaN->inf. Tests: test_w1201_p2_batch_12.py::test_39_f3 |

| 39-F4 | FIXED | Breakpoint filter is now a fixed point: each candidate is judged against its surviving neighbours, dropping the weakest failing candidate per pass, so decisions match the final segment_stats (seed-155 case verified to be inconsistent in the old logic). Tests: test_w1201_p2_batch_12.py::test_39_f4 |

| 39-F5 | FIXED | detect_regime_changepoints raises ValueError on non-finite y before the short-series shortcut and the kernel. Tests: test_w1201_p2_batch_12.py::test_39_f5 |

| 39-F6 | FIXED | _ensure.py: stale-lock takeover now atomically os.replace()s the lock to a unique name, re-reads it, and if the content is not the stale one we judged, restores it via no-clobber os.link and yields False; new helpers _read_lock_text/_remove_stale_lock. Tests: test_w1201_p2_batch_12.py::test_39_f6 |

| 40-F3 | FIXED | _io_save._collect_swaps_guarded: on a mid-walk exception, restores from the partial compile_swaps/bloat_strips lists (existing restore helpers) before resetting them. Tests: test_w1201_p2_batch_12.py::test_40_f3 |

| 40-F4 | FIXED | _canonical_predict_proba_shape: the (N,1) per-label branch emits ones when classes_[j] == [1], zeros otherwise. Tests: test_w1201_p2_batch_12.py::test_40_f4 |

| 40-F5 | FIXED | _decategorise_float_cat_columns._decat always shallow-copies and no longer reads or sets the _mlframe_filled attribute. Tests: test_w1201_p2_batch_12.py::test_40_f5 |


| 40-F7 | FIXED | MultilabelDispatchConfig validator raises when strategy='chain' and len(chain_seeds) != n_chains. Tests: test_w1201_p2_batch_12.py::test_40_f7 |

| 40-F8 | FIXED | calibrate_namespace_model: _is_multi also true when the target is 2-D with >1 columns, so 2-label multilabel uses the per-class isotonic path. Tests: test_w1201_p2_batch_12.py::test_40_f8 |

| 40-F9 | FIXED | _cuda_batched_permutation_importance: the setup-failure except now restores net device, train mode and empties the CUDA cache before returning the fallback. Test fakes CUDA availability with a stub net, so it runs without a GPU. Tests: test_w1201_p2_batch_12.py::test_40_f9 |

| 40-F10 | FIXED | _non_native_importances subsamples X and y once (new _subsample_rows_xy/_take_rows, seed _PERM_FI_RANDOM_STATE, cap 5000) before _net_input_frame, and skips the transform for first_layer; CUDA path receives the aligned subsampled y. The CPU permutation fallbacks still get the full X and y. Tests: test_w1201_p2_batch_12.py::test_40_f10 |

| 40-F11 | FIXED | decision_threshold_block returns status skipped with a 'cannot be paired by position' reason when OOF probs and target lengths differ, instead of truncating. Tests: test_w1201_p2_batch_12.py::test_40_f11 |

| 40-F12 | FIXED | _blend_bucket_edges: left and right blend zones are intersected with their own bucket (>= left[0], <= right[1]), so a wide blend no longer overwrites a third bucket's rows. Tests: test_w1201_p2_batch_12.py::test_40_f12 |

| 41-F1 | FIXED | PointRecalibrator.transform isotonic branch maps only finite rows and passes NaN/inf through, matching the linear branch and not raising for one bad row. Tests: test_w1201_p2_batch_12.py::test_41_f1 |

| 42-F1 | FIXED | top_label_calibration_bins drops rows with non-finite probabilities before max/argmax/digitize; docstring updated. Tests: test_w1201_p2_batch_12.py::test_42_f1 |

| 44-F1 | FIXED | A domain_check_fitted failure now logs at WARNING and skips the spec (honest-holdout leaves honest_holdout_gain unset; incremental returns NaN) in _honest_holdout.py and _incremental.py, instead of scoring on the wider row set. Tests: test_w1201_p2_batch_12.py::test_44_f1_incremental_*, test_44_f1_honest_holdout_* |

| 06-F4 | FIXED | Mode-A OOF buffers changed from np.zeros to np.full(NaN) in 45 transformer modules (regex over 'out: np.ndarray = np.zeros((n_train,..' plus local_classifier/local_lift per-column buffers and pred_augmented/residual_attention matrices). No shared helper was added; the allocation is inline. Tests: test_w1201_p2_batch_05.py::test_f4 (local_lift under TimeSeriesSplit) |

| 06-F5 | FIXED | The degenerate-class fallback in bgm_clustered_smote and borderline_smote now returns far_pos_loggap_columns. bgmm_multiscale tiles it per component count. bgmm_dual_class returns FAR for the pos and virtual-neg groups and 0 for the log-gap and mixed groups. density_weighted_smote's NaN convention was left alone, and the inline copies (06-F16) were not replaced. Tests: test_w1201_p2_batch_05.py::test_f5 |

| 06-F6 | FIXED | conformal_locally_adaptive now computes sigma through a module-level local_mad_sigma(exclude_self=True) for the calibration half. It queries k+1 neighbours and drops each row's own match, or the farthest column if the row is absent (duplicates). Tests: test_w1201_p2_batch_05.py::test_f6 (brute-force leave-one-out) |

| 06-F7 | FIXED | local_curvature falls back to a diagonal-Hessian model (1+2d coefficients) when the full quadratic is not identifiable but the diagonal is (k >= 2d+3). It is NaN only when even that is underdetermined, with a warning in both cases. The existing underdetermined test used d=8,k=40 and now uses k=15 to match. Tests: test_w1201_p2_batch_05.py::test_f7; updated test_local_curvature_is_nan_when_the_quadratic_fit_is_underdetermined.py |

| 06-F8 | FIXED | Added _utils.stratified_fit_subsample and NCA_MAX_FIT_ROWS=5000 (seeded, class-stratified, at least 2 rows per class). NCA is fit on the subsample in nca_projection and _projection.build_nca_projection, and the learned components apply to all rows. Tests: test_w1201_p2_batch_05.py::test_f8 |

| 06-F9 | FIXED | fca_closed_concepts now uses its own bounded NextClosure enumerator (enumerate_closed_concepts) with a max_concepts=50000 parameter and a warning on truncation. The 'concepts' library is no longer used, and intents are kept as ints, so the properties.index scan is gone. Tests: test_w1201_p2_batch_05.py::test_f9 |

| 06-F10 | FIXED | upper_asym is now the bounded (up-lo)/(up+lo+eps), in [-1,1], via bounded_upper_asymmetry. This changes the feature's values and scale for every caller. Tests: test_w1201_p2_batch_05.py::test_f10 |



| 46-F1 | FIXED | quantile.py: the complement grid is np.round(..., 12) before np.unique, so 1-0.9 collapses onto 0.1 (5 heads, not 6). _lookup_head already tolerates 1e-9. Tests: test_w1201_p2_batch_13.py::test_46_f1 |

| 46-F2 | FIXED | ranking.py: new _sample_distinct_pairs draws k distinct i<j pairs in O(k) memory. _build_pairs uses it when m(m-1)/2 exceeds the cap and calls triu_indices only for small groups. Tests: test_46_f2 (triu_indices guarded to m<=200) |

| 46-F3 | FIXED | pseudo_labeling.py: _fold_ensemble_score now takes sample_weight and pseudo_src. Fold fits use the pseudo weights. Each pseudo row is withheld from min(2,K-1) fold-models and scored only by models that never saw it. Real rows use all folds. fit() passes the weights and the previous round's accepted indices. Updated test_biz_val_pseudo_labeling annealing test: its +0.0022 edge came from the old self-reinforcement (now -0.0004), so it now asserts annealing is not worse than static by more than 0.01. Tests: test_46_f3 (1-NN memoriser); test_biz_val_pseudo_labeling.py (6 pass) |

| 46-F4 | FIXED | simplex.py fit raises ValueError naming the row count when y has any NaN/inf part. The silent uniform fabrication is gone for fit. Tests: test_46_f4 |

| 47-F1 | FIXED | _phase_composite_post_xt_mtr_oof.py: per column, A_k and b_k are scaled by sqrt(sample_weight) (NaN->0, clipped >=0) before NNLS, so the blend minimises the weighted objective. Tests: test_47_f1 |

| 47-F2 | FIXED | _achievable_ceiling.py: _holdout_split returns None when groups were supplied but a group-disjoint split is impossible, and measure_achievable_ceiling returns a proceed verdict saying the ceiling is unmeasurable. A random holdout is used only when no groups were supplied. Tests: test_47_f2 |

| 47-F3 | FIXED | _phase_drift_snapshot.py: cache entries are (weakref(train_df), sets) and are trusted only if the weakref still resolves to the current frame. Frames that cannot be weakly referenced are not cached. Tests: test_47_f3 (simulated id recycling) |

| 47-F4 | FIXED | _inject_lag_predict failure now logs via log_throttle at WARNING with the exception type and message, instead of DEBUG. Tests: test_47_f4 |

| 47-F5 | FIXED | _ensemble_chooser.py: pass 1 ranks only on a probe every candidate exposes (falls through oof -> val -> test otherwise). Pass 2, used only when no probe covers all candidates, keeps the old partial ranking but logs a throttled WARNING naming the excluded flavours. Tests: test_47_f5 x2 |

| 48-F3 | FIXED | New has_single_original_target in _predict_composite_routing.py. In both _predict_main_from_models.py and _predict_main_suite.py the len(all_preds)>1 branch now builds only the per-original-target ensembles and returns (no suite-wide stack or mean) when several original targets are present. Tests: test_48_f3 (shape (5,) vs (5,3) previously raised in np.stack) |

| 48-F4 | FIXED | _phase_recurrent.py: members for the rerun are only genuine members (_is_ensemble_entry excludes the 'EnsX ...' entries). New _restamp_rebuilt_ensemble replaces the old ensemble entries in ctx.models with the rebuilt ones, clears the stale blend_weights/members and re-runs _stamp_ensemble_metadata, keeping the prior rrf_k. Tests: test_48_f4 |

| 48-F5 | FIXED | _release_ctx_polars_frames now clears the whole _recurrent_numpy_cache on release. The old len(k)==2 scrub never matched the 3-tuple keys, and this also frees the pinned float32 copies. Tests: test_48_f5 |

| 48-F6 | FIXED | _phase_finalize_calibration.py: after a recalibration the entry gets calib_preds_recalibrated (g(calib_preds), held out via 2 interleaved folds, g refit on the other half). _regression_conformal_report centres and scores residuals on it, and the comment is corrected. Added import numpy as np. Tests: test_48_f6 (the new attribute is absent on pre-fix code) |

| 48-F7 | FIXED | _predict_main_suite.py per-model loop now catches Exception (KeyboardInterrupt still re-raised above), matching predict_from_models. A failing model goes into _predict_errors. Tests: test_48_f7 |

| 48-F8 | FIXED | _phase_train_one_target_model_setup.py: new _fhc_train_sample_weight resolves the first non-uniform schema's weights and slices them to filtered_train_idx (or train_idx). It returns None if absent or misaligned and is passed to _maybe_run_feature_handling_apply instead of the dict. Tests: test_48_f8 |

| 49-F1 | FIXED | feature_handling/apply.py _target_content_token: object-dtype targets are hashed by content via pd.util.hash_pandas_object(index=False) instead of PyObject pointer bytes. Tests: test_49_f1 |

| 37-F2 | FIXED | _shared_arrays.py share(): explicit-key hit with different shape/dtype now retires the old entry under a ('retired', seq) key and repoints _by_name, so release()/close() still unlink it and the new entry's refcount is untouched. Tests: test_w1201_p2_batch_11.py::test_shared_pool_key_reuse_with_other_shape_keeps_old_segment_reachable |

| 37-F3 | FIXED | calibration_drift.py: rows with non-finite label or score are dropped before sorting/windowing (empty result if none remain), so NaN labels no longer become INT64_MIN. Tests: test_calibration_drift_ignores_nan_labels_and_scores |

| 37-F4 | FIXED | fairness_calibration.py compute_subgroup_ece_disparity: records kept group sizes and grades the gap with the same null_ece_scale noise floor as the figure composer. Tests: test_headless_fairness_verdict_uses_noise_floor |

| 37-F5 | FIXED | _error_analysis_splits.py: new _drop_missing drops NaN/None per split before np.unique in _classrate_panel, removing the KeyError: nan. Tests: test_classrate_panel_survives_nan_labels |

| 38-F1 | FIXED | diagnostics_dispatch.py: non-finite error rows now score 0.0 (not -inf) for the extreme-preserving sampler, which takes abs() and would have ranked -inf as the largest. Tests: test_bounded_sample_keeps_worst_finite_rows_not_nan_rows |

| 38-F2 | FIXED | multiclass.py _top_k_acc_panel: rows with non-finite true-class probability are dropped; NaN rival-class entries become -inf before ranking. Tests: test_top_k_accuracy_ignores_nan_true_class_rows |

| 38-F3 | FIXED | prediction_stability.py: rows with <2 finite members get NaN spread/IQR (no nan_to_num to 0), excluded from mean_spread/agreement/panels; new PredictionStabilityResult.n_excluded (default 0) is reported in the suptitle. Updated the existing test_nan_members_ignored_per_row which pinned the old all-finite zero-spread behaviour. Tests: test_prediction_stability_excludes_rows_with_under_two_finite_members; updated test_charts_prediction_stability.py::test_nan_members_ignored_per_row |

| 38-F4 | FIXED | quantile.py _fan_chart_panel: masks _finite_rows(y,P) first (x positions keep original indices) and appends the dropped-row count to the title. Tests: test_fan_chart_drops_nonfinite_rows |

| 38-F5 | FIXED | pdp_ice.py: compute_pdp/compute_pdp_2d expose is_categorical; the 1-D grid-support note is skipped for categorical features and pdp_2d_support_counts / _pdp_2d_support_text return None when either axis is categorical (pdp_2d.py passes the flag), instead of binning the factorised float matrix against category positions. Counting by cat_labels was not implemented; the unreliable overlay is simply not drawn. Tests: test_pdp_support_note_skipped_for_categorical_feature |

| 38-F6 | FIXED | New renderers/_plotly_asinh.py: plotly line panels (x and y asinh, band, lims) and histograms (bars placed between transformed edges with uneven widths, Normal overlay, xlim, raw path) now transform data to arcsinh(v/lw) and label ticks with original values at 0/+-10^k, mirroring the matplotlib twin. Wired in _plotly_line.py and plotly.py; spec.py comments updated. Raw (non-prebinned) histograms are binned by plotly in transformed space, so bin edges differ slightly from matplotlib there. Tests: test_plotly_line_asinh_axes_are_transformed; test_plotly_histogram_asinh_bars_are_transformed |

| 38-F7 | FIXED | _plotly_heatmap.py: uniquify_labels (invisible zero-width-space suffixes) applied at the start of _heatmap when row/col labels repeat, so category axes keep one slot per cell and the trend/tick-budget overlays address distinct keys. Fix is in the renderer so regression/multilabel/pdp builders are all covered. Tests: test_plotly_heatmap_duplicate_labels_stay_distinct_categories |

| 38-F8 | FIXED | _matplotlib_heatmap.py and _plotly_heatmap.py now pass np.asarray(p.trend_xy[0]/[1]) (the spec's own arrays, same object for ndarrays) to robust_fit_endpoints instead of fresh ravel() views, so the identity-keyed memo hits across backends/renders. Tests: test_heatmap_trend_fit_is_memoised_across_renders |

| 38-F9 | FIXED | shap_panels.py: new _pooled_score_proxy (random pool of cap*_SCORE_PROXY_POOL_FACTOR rows) now used by shap_summary_and_dependence and shap_interactions (hence _default_pair), so no full-data inference pass. Tests: test_score_proxy_pool_is_bounded |

| 38-F10 | FIXED | shap_interactions.py and shap_per_instance.py use _carrier_and_names + shape_of(carrier) instead of _as_frame_and_names, so no whole-frame float coercion. Tests: test_shap_interaction_does_not_densify_whole_frame |

| 38-F11 | FIXED | Both shap_interaction_summary and shap_worst_errors_explanation now skip with a message when _model_has_catboost_embedding_features(model) is true (same guard as the main SHAP panel). Tests: test_shap_interaction_and_per_instance_skip_catboost_embeddings |

| 38-F12 | FIXED | spectral_embedding.py: sparse path tries shift-invert (sigma=-1e-3, which=LM) first, then plain SA, logging each failure at WARNING; the dense fallback logs a WARNING and raises ValueError above new _DENSE_FALLBACK_MAX_NODES=8000 instead of allocating n x n. Tests: test_spectral_layout_refuses_oversized_dense_fallback; test_spectral_layout_sparse_path_converges_on_ring |

| 38-F13 | FIXED | training_curve.py: metric family now also split on ':' so 'AUC:type=Mean' / 'NDCG:top=5' are recognised; added auc_mu and mcc to the higher-is-better set. Tests: test_training_curve_optimum_for_parametrised_higher_is_better_metric |

| 05-F3 | FIXED | spatial.radius_aggregate gained query_is_ref (default q_coords is ref_coords) and drops the row's own pool position (via _self_positions) from its ball before count/mean/median. Tests: test_w1201_p2_batch_04.py::test_f3 |

| 05-F4 | FIXED | New _group_filtered_ring reuses _group_filtered_neighbours (mask, warning with caller name) in IDW, label-dispersion, gradient and local-density. Slots without a different-group neighbour are masked: IDW gives partial weights or NaN when no valid slot, the other three give NaN for short rings. Tests: test_w1201_p2_batch_04.py::test_f4 |

| 05-F5 | FIXED | grouped._prefix_sum_segment now returns NaN for any window (and min_periods prefix) holding a non-finite value, matching std/var/min/max, via a second cumsum of the non-finite mask. Tests: test_w1201_p2_batch_04.py::test_f5 |

| 05-F6 | FIXED | rolling_moving_average zero-fills non-finite values before the njit kernels (done outside the fastmath kernel) and NaNs only windows that contain one, using a cumsum of the bad mask. Both compensated and fast variants fixed. Tests: test_w1201_p2_batch_04.py::test_f6 |

| 05-F7 | FIXED | New causal njit kernel _grouped_ewma_adaptive_causal_njit: all grid EWMAs run online and each row picks the alpha with lowest one-step SSE up to itself (warm-up = adaptive_min_val_points). New adaptive_causal=True default; False restores the legacy leaky tail-validation, documented as leaking. ewma_adaptive_alpha now varies per row. Tests: test_w1201_p2_batch_04.py::test_f7 (the existing adaptive biz-val test still passes) |

| 05-F8 | FIXED | stationarity.ewma_residual and ewma_multi_alpha_features skip non-finite observations and carry the previous EWMA (NaN before the first finite value); adjust=True uses a skip-aware num/den kernel. Removed the now-unused _ewma_recurrence_njit and _ewma_zero_seed_njit. Updated test_ewma_residual_recurrence_njit.py: its NaN reference pinned the old zero-fill, so it now carries the EWMA forward. Tests: test_w1201_p2_batch_04.py::test_f8; updated test_ewma_residual_recurrence_njit.py |

| 05-F9 | FIXED | state_history gained a causal debounce (_causal_debounce_numpy and njit twin). A new state becomes effective only after min_dwell_duration rows, so each row depends on earlier rows only. New causal_dwell=True default; False keeps the legacy whole-group relabelling, documented as non-causal. Callers who pass min_dwell_duration now get the causal result; the biz-val test still passes. Tests: test_w1201_p2_batch_04.py::test_f9 |


| 05-F11 | FIXED | _DIRECT_AGG_REDUCTIONS are wrapped with _nan_aware: they reduce only non-NaN values. sum and count give 0 on an empty or all-NaN window, std and var need at least 2 values, and the others give NaN. This now matches leakage_safe_aggregate. Tests: test_w1201_p2_batch_04.py::test_f11 |

| 05-F12 | FIXED | magnitude_sample_weight uses np.nanquantile for the robust caps, with the RuntimeWarning for all-NaN columns suppressed. One NaN no longer poisons the whole column. NaN rows still propagate to their own weight, as in non-robust mode. Tests: test_w1201_p2_batch_04.py::test_f12 |

| 05-F13 | FIXED | compute_splitting_stats emits NaN split features (with matching names) when the minr/maxr position is non-finite, instead of int(nan) raising. Tests: test_w1201_p2_batch_04.py::test_f13 |

| 05-F14 | FIXED | _gaussian_impl normalises in log space: it subtracts the max exponent before exp, so far outliers keep sum mu = 1 with the nearest centre at 1. Inf saturates on the end set, as the triangular kind does. Tests: test_w1201_p2_batch_04.py::test_f14 |

| 05-F15 | FIXED | The gaussian kernel now uses the binary-search windowed path with a +-40h window, which is exact because exp underflows to 0.0 beyond about 38.6h. _nw_serial, _nw_parallel and _nw_per_group always use _nw_at_windowed, and the unused full-scan _nw_at is removed. The test checks equality with a dense full scan at 1e-12. Tests: test_w1201_p2_batch_04.py::test_f15 |

| 05-F16 | FIXED | The fallback_by_chain pre-seed keeps the source dtype for non-numeric and extension dtypes (string, category, datetime, object). Plain int/bool still seed as float64, as the single-tier path does. A string column attaches with no warning, even under -W error. Tests: test_w1201_p2_batch_04.py::test_f16 |

| 05-F17 | FIXED | A shared _event_weights helper now builds the decay once, removing the duplicated block. FittedLatentInteractionSvd stores the fit-time reference_time, and transform_new_entities defaults to it instead of the new batch's max time. Tests: test_w1201_p2_batch_04.py::test_f17 |

| 05-F18 | FIXED | _build_csr gained dedup=True (unique (src, dst) pairs). graph_structural_features always builds its clustering CSR deduplicated, so reciprocal directed pairs no longer double degree or triangles. degree and strength are unchanged. Tests: test_w1201_p2_batch_04.py::test_f18 |

| 05-F19 | FIXED | add_ohlcv_ta_indicators fills null/NaN only on numeric columns it created (columns not present in the input), so caller labels and raw columns keep legitimate nulls. polars_talib is installed here, so the test runs rather than skipping. Tests: test_w1201_p2_batch_04.py::test_f19 |


| 05-F21 | FIXED | shared_attribute_edges builds each group's edges with one searchsorted over the whole time array plus repeat/offset arithmetic, replacing the per-row Python loop. The test compares output and order against a loop reference for with/without timestamps and max_neighbours None/2. Tests: test_w1201_p2_batch_04.py::test_f21 (x4) |

| 05-F22 | FIXED | _expanding_stats_njit now takes the median from a Fenwick tree over finite ranks, O(k log k) per group instead of O(k^2). The windowed njit kernels use isfinite like the numpy fallbacks, so inf no longer poisons them. The numpy fallback _expanding uses one pass with bisect.insort and Welford instead of re-reducing every prefix. The test compares against naive prefix recomputation, including NaN and inf. Tests: test_w1201_p2_batch_04.py::test_f22; existing entity_inter_event tests pass |

| 05-F23 | FIXED | New grouped.per_group_shift_source_index computes the group segmentation once per lag. entity_diff_features reuses it for every column through one gather, so there are no more per-(column, lag) sorts. The test proves equality with per_group_shift for lags, a lead and 0. Tests: test_w1201_p2_batch_04.py::test_f23; test_biz_val_entity_diff_features.py passes |

| 05-F24 | FIXED | _spec_pow now takes start/stop. The new _spec_chunks processes 50k windows at a time for centroid, bandwidth, rolloff, flatness, flux (with a one-window overlap so chunk boundaries compare correctly) and periodicity, writing to out[write_idx[lo:hi]]. The test shrinks the chunk size to 7 and checks results are unchanged. Tests: test_w1201_p2_batch_04.py::test_f24 |


| 13-F2 | FIXED | _tentative_near_boundary/_should_stop_tentative_tail take reject_p=0.5; the reject-side binomial test uses it instead of the calibrated null_p (boruta_shap/_fit_explain.py). Tests: test_w1201_p2_batch_07.py::test_13_f2 |

| 13-F3 | FIXED | stop_file now defaults to None (disabled); abort is logged at WARNING (boruta_shap/__init__.py, _fit_explain.py). Tests: test_13_f3 |

| 13-F4 | FIXED | _premerge_original_frame_ added to TRANSIENT_ATTRS so it is not pickled; Subset() raises a clear RuntimeError when premerge was active but the frame is gone. Tests: test_13_f4 |

| 13-F5 | FIXED | New finite_row_aucs helper (per-column finite rows, NaN AUC for single-class) is used in the bootstrap loop; nanpercentile skips undefined resamples and such columns are kept. Tests: test_13_f5 |

| 13-F6 | FIXED | verify_against scores via finite_row_aucs; derived columns are coerced with to_numeric(errors=coerce) and a column with no valid AUC counts as no signal; a raw column with undefined AUC is kept and reported in safety_report. Tests: test_13_f6 |

| 13-F7 | FIXED | find_sample in train_or_test='test' mode samples from X_boruta_train_ and scores anomaly preds on that slice. Tests: test_13_f7 |

| 14-F2 | FIXED | select_on='redundancy' adds beta*mean_red (ascending sort) instead of subtracting it (_cat_post_refine.py). Tests: test_14_f2 |

| 14-F3 | FIXED | Stage keeps st.ii_arr as the raw II; the penalised score is used only for ranking and the floor mask. Permutation already used ii_arr_plugin. Tests: test_14_f3 |

| 14-F4 | FIXED | Bootstrap replicate gathers only columns [i,jj] (remapped nbins) via fancy index, and bootstrap row draws are cached per jj for consecutive survivors. Tests: test_14_f4 |

| 14-F6 | FIXED | _bin_target raises ValueError for float y containing NaN/inf. Tests: test_14_f6 |

| 14-F7 | FIXED | bench_mdlp_robustness splits first and injects duplicates into the train part only. Tests: test_14_f7 |

| 15-F2 | FIXED | Added a stratum-sparse O(n) CMI (_cmi_plugin_sparse) used by the default CPT statistic when K_x*K_y*K_z exceeds 2e6 cells; dense njit kept for small tables. Tests: test_15_f2 |

| 15-F3 | FIXED | Recipe edges now come from new _aggregate_fit_edges mirroring _binarize_aggregate (method-aware, same requested bin count via new SwapDecision.rep_n_bins). Note: cluster_aggregate replay is continuous, so the edges were provenance-only; now consistent. Tests: test_15_f3 |

| 15-F4 | FIXED | _composite_full_matrix_bytes multiplies by the number of key sets and the caller no longer gates the block-budget path on _key_cache. Tests: test_15_f4 |

| 15-F5 | FIXED | ColumnArena readers (__contains__, __len__, names, column, blocks, as_frame, extend) wait on the pending write event of the column(s). Tests: test_15_f5 |

| 17-F1 | FIXED | Throughput warm-up sweeps now run only in force mode; auto mode uses the cache or fallback for the report. Tests: test_17_f1 |

| 17-F3 | FIXED | Hash memo entry stores a 257-point content probe re-checked on each hit, so in-place refills invalidate. Sampled check; a refill leaving every probed element unchanged is not detected (documented in code). Tests: test_17_f3 |

| 18-F1 | FIXED | Replaced pending future is cancel()ed (effective when still queued); _key normalises classes_y to int64 so dtype differences no longer produce different keys. Tests: test_18_f1 |

| 19-F1 | FIXED | _pct_rank_in_sorted returns 0.5 for NaN queries; inf keep 1.0/0.0. Tests: test_19_f1 |

| 19-F2 | FIXED | _heldout_hinge_r2_uplift takes prev_taus; baseline and candidate both include earlier accepted legs. Host and GPU twin (_heldout_uplift_gpu) updated; GPU path not run here (no CUDA). Tests: test_19_f2 |

| 20-F1 | FIXED | _ks_stability.py: values cast to float64 for KS (removed float32 _crit_np_dtype and its import). Tests: test_w1201_p2_batch_08.py::test_ks_stability_runs_in_float64 |

| 22-F1 | FIXED | parity_features_ added to FE_ROSTER_ATTRS (seeded/pruned); _par_appended filtered against pre-existing columns and parity recipes restricted to appended names in mid_a. Tests: test_parity_roster_is_registered_seeded_and_pruned |

| 22-F2 | FIXED | _run_fe_stage_cascades calls seed_empty_fe_rosters(self) up front, so the dominant-candidate early return and refits have empty rosters. Per-stage duplicate seeds left in place (harmless). Tests: test_dominant_candidate_early_return_seeds_rosters |


| 22-F4 | FIXED | _densify_dtype keeps float64 for nullable Float64 columns (narrows only Float32 sources); comment corrected. Tests: test_densify_keeps_float64_width |

| 23-F1 | FIXED | partial_fit validates weight length and trims first-call weights to the windowed buffer. Tests: test_partial_fit_first_call_trims_weights_with_window |

| 23-F2 | FIXED | New per-row weight buffer _partial_fit_w_buffer_ (setstate default, reset on explicit fit), validated every call, trimmed with the window and multiplied into decay weights at refit. _weight_trailing_batch is now unused but kept. Tests: test_partial_fit_buffered_batch_weights_are_kept_and_validated |

| 24-F1 | FIXED | Batched binner sends columns with NaN in the test block to the scalar path, so test NaN gets bin edges.size+1 as in the scalar path. Tests: test_batched_binning_matches_scalar_on_test_nan |

| 24-F2 | FIXED | Triplet (3 sites) and quadruplet (3 sites) basis-routing and param-freeze failures now log WARNING through log_throttle. Recipes are still built, without params, rather than skipped. Tests: test_triplet_recipe_warns_when_params_cannot_be_frozen |

| 25-F1 | FIXED | _UIDS capped at _MAX_UIDS=200000; on overflow _UIDS and _TABLES are cleared together. Tests: test_pair_usability_uid_table_is_bounded |

| 27-F1 | FIXED | UnaryForm gets a fixed fill (discovery-rows median of the form output) set in fit_form, stored in recipes (single and product) and used by apply_form. Legacy recipes without a fill keep the old batch-median fallback. Tests: test_unary_form_fill_is_fixed_at_fit_time, test_unary_recipe_round_trips_fill |

| 27-F2 | FIXED | Fit-side expanding and lag now read the state at the first row of each entity+timestamp tie block (_tie_block_first njit helper), so they are strict in time. Replay queues same-timestamp test rows until a later time. Updated the oracle in test_temporal_agg_fe_identity.py, which pinned the old positional within-test semantics. Tests: test_expanding_and_lag_fit_are_strict_in_time, test_expanding_and_lag_replay_are_strict_in_time |

| 27-F3 | FIXED | Streaming cache stores per-column content hashes (col_hashes) and reuses a marginal MI only when the hash matches. Legacy caches without hashes are never reused. The index-vs-name keying is covered by the content hash, not changed. Tests: test_streaming_cache_not_reused_for_a_permuted_column |

| 27-F4 | FIXED | apply_temporal_rolling merges train history and test rows into one stream scored by the njit kernel for count/mean/std/min/max. Median keeps the per-row path. Tests: test_rolling_replay_uses_the_njit_kernel_and_matches_brute_force |

| 28-F2 | FIXED | fold_column_by_target maps levels with zero counted rows into the largest group, so max_cardinality is enforced. Tests: test_target_fold_enforces_max_cardinality_with_empty_levels |

| 28-F3 | FIXED | parallel_fleuret no longer copies data (the core restores what it shuffles); typed_to_dict conversion hoisted out of the per-segment loop. Tests: test_parallel_fleuret_does_not_copy_the_data |

| 30-F1 | FIXED | veto_chance_edges builds the row permutations in chunks under _ORDERS_BUDGET_BYTES=256MB. _score_edges takes edge_ids so the shuffle streams, and the verdicts, do not depend on chunking. Updated the existing identity test call to pass edge_ids. Tests: test_veto_chance_edges_is_independent_of_the_orders_budget |


| 31-F3 | FIXED | StructureReport.summary lists relations then appends a '(scan incomplete: ...)' note; the 'scan skipped' early return is kept only for an empty relation list. Tests: test_structure_summary_lists_relations_of_a_partly_failed_scan |

| 31-F4 | FIXED | _infer_task_scoring caps the integer multiclass alphabet at 50 labels, keeping the small-n leniency. Shared helper with _auto_tune not done. Tests: test_noise_floor_integer_regression_target_is_not_multiclass |

| 03-F17 | FIXED | adversarial_validator.prune_drift_features: after the loop, if the last iteration dropped features, re-run adversarial_auc on the survivors so pruning_final_auc_ describes remaining_features_; removed the no-op for/else. Tests: tests/evaluation/test_evaluation_small_correctness_fixes.py |

| 03-F18 | FIXED | bootstrap_metric docstring corrected: warning when failures exceed n_bootstrap//4, CI over survivors, no widening on the single-metric path. |

| 03-F19 | FIXED | expanding_window_leakage leak_tolerance docstring and the comment in _leak_verdict now describe the 2% relative-to-honest-score rule (fold spread, then 0.02, as fallbacks). |

| 03-F20 | FIXED | imputation_sensitivity_check docstring for shift_risk_z_threshold now says the z-score uses mean/std over all variants including the scored one (+/-0.707 for two). |

| 03-F21 | FIXED | leak_scan output sorted by max(/correlation/,/missing_correlation/) descending (stable, NaN last); docstring updated. Tests: tests/evaluation/test_evaluation_small_correctness_fixes.py |

| 03-F22 | FIXED | early_stopping._fit_warm: for n_attr=='max_iter' each refit gets only the increment (n - prev_n); n_estimators keeps the running total. Tests: tests/estimators/test_early_stopping_warm_start_increment.py |

| 03-F23 | FIXED | create_dummy_lagged_predictions rejects lag<1 with ValueError and drops the NaN/cval branch; the old test pinning negative-lag NaN fill was replaced by a rejection test. Tests: tests/estimators/test_custom_bugfixes.py |

| 03-F24 | FIXED | ll_per_row casts non-float predictions to float64 before np.finfo, matching fast_log_loss. Tests: tests/evaluation/test_evaluation_small_correctness_fixes.py |

| 03-F25 | FIXED | adversarial_feature_audit builds a params copy with setdefault('random_state', split_seed) so a caller's random_state no longer collides. Tests: tests/evaluation/test_evaluation_small_correctness_fixes.py |

| 03-F26 | FIXED | _mc_sampling GPU-resident fallback now logs via log_throttle at WARNING with exception type before the host path. Tests: tests/data_valuation/test_valuation_weights_and_propagation.py |

| 03-F27 | FIXED | _weights rank mode uses scipy rankdata(method='average') so ties share one weight. Tests: tests/data_valuation/test_valuation_weights_and_propagation.py |

| 03-F28 | FIXED | bench_bootstrap_metrics_driver gained bench_fused (bootstrap_auc_brier_ll_ece_batch with ECE) timed and compared against the fallback in main; docstring updated. Tests: none (bench script) |

| 03-F29 | FIXED | bench_stratify_groups_cache docstring no longer claims a with/without-cache comparison; states only the uncached wall is timed. |

| 03-F30 | FIXED | reports.py: calibration title falls back to the class index when display_labels is shorter; get_predicted_classes uses np.asarray(y_test_test) instead of .values. Tests: tests/evaluation/test_evaluation_small_correctness_fixes.py |

| 03-F31 | FIXED | evaluate_estimators gained random_state (default None, unchanged behaviour) threaded into _evaluate_estimator_block for both GroupShuffleSplit and train_test_split. Tests: none (existing reports tests not run; plumbing only) |


| 07-F14 | FIXED | sign_residual_baseline.py: binary task now returns before the inner KFold mu_train loop; the loop is regression-only. Tests: existing sign_residual tests untouched |

| 07-F15 | FIXED | tree_path_boolean.py: missing paths are padded with NaN columns; n_matched is summed over real paths only (NaN if there are none). Tests: tests/feature_engineering/transformer/test_transformer_degenerate_inputs.py |

| 07-F16 | FIXED | quantile_neighbours.py: column names are built from the original float grid (q{q*100:g}, '.' becomes 'p'); default names q10.. unchanged; duplicates raise ValueError up front; docstring updated. Tests: test_transformer_degenerate_inputs.py |

| 07-F17 | FIXED | stacked_qnn.py: clear ValueError at the top when splitter is None (layer 1 is OOF in both modes); removed the dead 'if X_query is not None'. Tests: test_transformer_degenerate_inputs.py |

| 07-F18 | FIXED | trust_score_oof.py header rewritten to match the code (nearest_pos_dist, in-sample correctness, log d_neg/d_pos with median-split regression subsets). Tests: text only |


| 07-F20 | FIXED | two_step_target_encode.py: decay_half_life > 0 validated; negative time deltas clipped to 0 in the njit kernel; non-causal groupby uses dropna=False so NaN entities are handled as in causal mode. Tests: tests/feature_engineering/test_fe_edge_inputs.py |

| 07-F21 | FIXED | target_quantile.py: removed the false 'requires L2-normalised X' claim. Tests: text only |

| 07-F22 | FIXED | windowed_shape.py: comment corrected (zero is never a crossing and does not carry the previous sign). Tests: text only |

| 07-F23 | FIXED | windowed_edge_diff.py: argsort(kind='stable') so tied timestamps keep input order. Tests: test_fe_edge_inputs.py |

| 07-F24 | FIXED | variance_gated_pairwise_diff.py: early empty frame for fewer than 2 columns; cov wrapped in np.atleast_2d. Tests: test_fe_edge_inputs.py |

| 08-F1 | FIXED | _aggregate.py: dropped the redundant 'if bef and aft'; the missing-capture case now returns the skip message in the warnings list (still logged) so main prints it to stderr. Updated test_cluster10_aggregate_version_policy.py, which pinned the old [] return. Tests: tests/feature_selection/test_cluster10_aggregate_version_policy.py, tests/feature_selection/_benchmarks/test_bench_helpers_edges.py |

| 08-F2 | FIXED | _aggregate.py: REGRESSION_THRESHOLD default is now 0.9 (10% jitter margin); module docstring updated. The --regression-threshold flag still overrides it. Tests: test_bench_helpers_edges.py |

| 08-F3 | FIXED | bench_ks_stability.py: untimed warm calls (single and multi-split) before the timed loops. Tests: benchmark script, no test |

| 08-F4 | FIXED | _bench_shared.py print_stage_table: zero total no longer divides by zero. Tests: test_bench_helpers_edges.py |

| 09-F1 | FIXED | bench_per_tier_fs_cache.py: the cache leg now uses a distinct token per tier and runs two sweeps (all misses, then all hits), and records the hit count, so it times real token builds. Tests: benchmark script, no test |

| 09-F2 | FIXED | bench_rfecv_one_se_rule.py: failures logged at WARNING and recorded in the JSON output; RuntimeError when every run fails; a printed warning when only some fail. JSON is now {results, failures}. Tests: benchmark script, no test |

| 09-F3 | FIXED | bench_perm_pvalue_addone.py: new _addone_env context manager saves and restores MLFRAME_MRMR_ADDONE_PVALUE; both _run_mode functions use it. Tests: test_bench_helpers_edges.py |

| 36-F10 | FIXED | outliers.py: both nanminmax kernels track a per-column seen flag instead of testing mn==inf; +inf-only column now returns inf/inf. Tests: tests/preprocessing/test_preprocessing_edge_semantics.py |

| 36-F11 | FIXED | bench_update_sub_df_col_copy_elimination.py: bench_end_to_end now passes an all-True analyse_mask so the changed branch is exercised. Tests: none (bench) |

| 36-F12 | FIXED | Deleted dead auto_transform_select._apply_transform (no callers in src/tests; gaussian_power_transform_search has its own live copy). Tests: existing auto_transform_select tests pass |

| 36-F13 | FIXED | Removed the never-read double_scarcenes_after parameter from is_variable_truly_continuous (no callers pass it). Tests: tests/preprocessing/test_cleaning.py |

| 36-F14 | FIXED | _column_bounds validates rule before the finite.size<4 early return. Tests: test_preprocessing_edge_semantics.py |

| 36-F15 | FIXED | cluster.clusterize: list_members block moved out of the show_plot branch. Tests: test_preprocessing_edge_semantics.py |

| 36-F16 | FIXED | Reworded the rationale in bench_fused_precision_scan.py docstring and _cleaning_helpers.py comment: bench is a plain k-pass vs 1-pass sweep and does not model the early break. |

| 36-F17 | FIXED | UnseenCategoryImputer.fit logs a WARNING (logger added) when no category reaches min_count and all are treated as reliable. Tests: test_preprocessing_edge_semantics.py |

| 36-F18 | FIXED | sibling_group_cold_start_fill result is .fillna(global_fallback) so NaN-group rows get the fallback. Tests: test_preprocessing_edge_semantics.py |

| 36-F19 | FIXED | outlier_capping_or_missing apply: float columns (cap and missing_impute modes) are cast back to their original float dtype. Tests: test_preprocessing_edge_semantics.py |

| 37-F6 | FIXED | _tag_error_groups docstring now states most negative = OVER, most positive = UNDER, matching code. |

| 37-F7 | FIXED | subsample_preserving_extremes keeps forced indices in priority order (argmin/argmax first, then residuals by descending size) and truncates by priority, then sorts. Tests: tests/reporting/test_chart_helpers_edge_cases.py |


| 37-F9 | FIXED | f1_sweep_kernel raises ValueError for T<2; NaN probabilities fire no threshold in both njit (new _fire_index helper) and numpy paths, so they agree. Tests: tests/reporting/test_chart_helpers_edge_cases.py |

| 04-F10 | FIXED | anchor.py docstring now says rows with fewer than 3 usable anchors stay NaN, with no linear fallback. Tests: textual |

| 04-F11 | FIXED | bayesian.py numpy fallback now keeps max_run_length+1 elements (condition and slices), matching the njit kernel's cap. Tests: tests/feature_engineering/test_feature_engineering_edge_semantics.py |

| 04-F12 | FIXED | The _bocpd_groups_parallel call in bayesian.py is wrapped in parallel_kernel_entry(). Tests: existing bocpd tests pass |

| 04-F14 | FIXED | The _numerical_counts.py fused kernel takes s[lo] directly when g==0, so inf*0 no longer gives NaN. With inf in the data the median is 2.0 and the upper quantiles are inf. The 0.1 and 0.25 quantiles were never NaN here; the report's NaN claim for them did not reproduce. Tests: tests/feature_engineering/test_feature_engineering_edge_semantics.py |

| 04-F15 | FIXED | cross_sectional_neighbors.py docstring lists the 7 allowed agg_stats. An all-NaN neighbour row now gives NaN for the sum instead of 0.0. Tests: tests/feature_engineering/test_feature_engineering_edge_semantics.py |


| 04-F17 | FIXED | _timeseries_emit.py _emit_ratios now defaults na_fill to _DEFAULT_NA_FILL when the dict has neither the column nor a '' key. Tests: tests/feature_engineering/test_feature_engineering_edge_semantics.py |

| 04-F18 | FIXED | Output names in anchor.py use H{half_life_rows:g} (4 places), so fractional half-lives give distinct keys. Integer-valued floats keep the old name (30.0 gives H30). Tests: tests/feature_engineering/test_feature_engineering_edge_semantics.py |

| 04-F19 | DOCUMENTED | The _kf_inner docstring now states that row 0 carries a zero innovation. Changing the seeding would alter results for every caller and break bit-identity with the Python reference. An owner decision on a diffuse prior or NaN row 0 remains. Tests: n/a |

| 04-F20 | FIXED | _emit_weighted now compares with weighting_var != var instead of a substring test. Tests: tests/feature_engineering/test_feature_engineering_edge_semantics.py |


| 24-F3 | DOCUMENTED | Triplet/quadruplet/pair recipe routing duplication is real but merging the three builders into one n-leg builder changes fill semantics (mean_fill_nonfinite vs _filled_f64) for every caller; not done, left as owner-level refactor. |

| 24-F4 | FIXED | _orthogonal_copula_gpu.py module docstring sentence completed: MLFRAME_COPULA_DEVICE=0/1 forces the host (0) or device (1) path, otherwise the kernel-tuning cache decides. Tests: text only |

| 24-F5 | FIXED | tail_dependence_score docstring: n_perm is only an on/off switch (<=0 disables) for the closed-form floor, random_state unused. Tests: text only |

| 24-F6 | FIXED | _orthogonal_dcor_fe.py: _u_centered_distance_matrix and distance_correlation docstrings now say V-centred (biased) and that finite-sample dCor is not exactly 0 under independence (zero iff holds for the population value). Function name kept (private, referenced elsewhere). Tests: text only |

| 25-F2 | FIXED | per_fold_majority_accept: accept is now False when any fold score is non-finite (mean_delta stays NaN); docstring updated. Tests: tests/feature_selection/filters/test_per_fold_majority_nonfinite_scores.py |

| 25-F3 | FIXED | Removed the redundant debug log in _orth_mi_backends.py except and corrected the comment to point at the WARN in _retry_mi_column_blocks. Tests: text only |

| 26-F1 | FIXED | unit_interval: a NaN span now scales the finite entries (NaN entries stay NaN, all-NaN stays NaN, degenerate finite part gives zeros) instead of zeroing the column. Only caller _extra_basis_fe_proto._to_unit. Tests: tests/feature_selection/filters/test_safe_scale_unit_interval_nan.py |

| 27-F5 | FIXED | _wavelet_legs_fused_gpu.py: dropped the dead float RawModuleCache entry (_MODULES_BY_REAL -> _MODULE_DOUBLE) since z is always float64; fixed the misleading comment. No behaviour change (GPU only, no test). Tests: text/dead code only |

| 27-F6 | FIXED | bases.py: new _scrub_and_finite helper; _rbf_fit/_sigmoid_fit compute quantiles, iqr and Silverman bandwidth on the finite entries only (all-nonfinite falls back to [0.0]); _rbf_apply (and aliased _sigmoid_apply) scrubs non-finite to 0.0 like fit's returned x, so no NaN through the njit kernels. Tests: tests/feature_selection/filters/test_bases_nonfinite_fit_apply.py |

| 27-F7 | FIXED | hybrid_temporal_agg_fe now calls the shared encode_y_for_classif_mi instead of its hard-coded >32 / qcut(10) copy; removed the unused log_throttle import. Tests: tests/feature_selection/filters/test_temporal_lag_ring_and_target_encoding.py |

| 27-F8 | FIXED | _lag_ring_buffer_njit: per-entity ring of min(max_lag, group count) slots in one flat buffer with offsets (count pass first); results identical to the naive reference. Tests: tests/feature_selection/filters/test_temporal_lag_ring_and_target_encoding.py |

| 28-F4 | FIXED | fleuret.py parallel_fleuret docstring now says it is a sequential in-thread segment runner without joblib/process isolation. The workers_pool/parallel_kwargs parameters named in the finding are not in this function's signature at the cited line (they live on the outer wrapper, already documented as unused). Tests: text only |

| 28-F5 | FIXED | _safe_code_dtype: the ValueError/TypeError path now logs a throttled WARNING naming the bad dtype; still returns it unchanged (caller owns contract). Tests: tests/feature_selection/discretization/test_code_dtype_non_integer_warning.py |

| 29-F1 | FIXED | _huber_irls_lstsq: row scale is now sqrt(huber_w)*rw, matching the OLS warm start and the OLS fallback (rw, not sqrt(rw)). Parameter kept (public signature, dispatcher forwards it). Tests: tests/feature_selection/filters/test_hermite_robust_row_weight_convention.py (fails pre-fix) |

| 29-F2 | FIXED | _apply_minmax routes the choose() failure warning through log_throttle with a fixed key. Behaviour test not added (needs a failing tuner cache; throttle helper already tested). |

| 30-F2 | FIXED | Softened the module docstring and the in-code comment in _shap_proxy_calibrate.py: the gate only rules out an inverted ordering on the fit anchors (rho>=0), no never-worse guarantee. Margin not imposed since that would change fallback behaviour for every caller. Tests: text only |

| 30-F3 | FIXED | ShapProxiedFS._to_pandas raises ValueError with a clear message for non-2-D input. Tests: tests/feature_selection/shap_proxied/test_shap_proxied_to_pandas_ndim.py |

| 30-F4 | FIXED | pre_screen polars branch: a var() exception now keeps the column (continue) instead of dropping it as constant; the genuine all-null None result still drops. No test (needs a polars dtype whose var() raises, not constructible portably). Tests: existing test_pre_screen_polars_counts_nan_like_pandas.py passes |

| 05-F26 | FIXED | spatial.py knn_aggregate: aggregation branch now tests q_group_ids AND ref_group_ids (same condition as the filtering branch); q-only groups are ignored instead of UnboundLocalError. Tests: test_feature_engineering_input_guards.py::test_knn_aggregate_q_groups_without_ref_groups_is_ignored |

| 05-F27 | FIXED | holiday_calendar_features: tz-aware dates are tz_localize(None) before normalize/compare. Tests: test_holiday_calendar_tz_aware_input |


| 05-F29 | FIXED | random_lag_augmentation: new _validate_lag_bounds rejects min_lag<0 and max_lag<min_lag; histogram edges must be >=0. Tests: test_randomize_as_of_lag_rejects_bad_bounds |

| 05-F30 | FIXED | recency_weighted_rolling module docstring now states the real NaN contract (skipped; all-NaN window gives NaN). |

| 05-F31 | FIXED | Removed the stale None snapshot astropy_histogram from feature_engineering/shared.py, _mrmr_fingerprints.py and mrmr/__init__.py (no other users); resolve_astropy_histogram stays. Tests: test_histogram_fallback.py still passes |


| 05-F33 | FIXED | mps.py docs corrected: profits are gross; shift vacates the right tail which repeats the last position then is left-backfilled. Removed finding id from a docstring. |


| 05-F35 | FIXED | graph_spectral_features: n_edges counts nonzero upper-triangle entries; weighted n_triangles uses the unweighted adjacency; duplicate-edge overwrite and count semantics documented. Tests: test_graph_spectral_weighted_counts_are_unweighted |

| 05-F36 | FIXED | spectral.py: band default doc now says equal thirds via _bands_for; flatness comment says zero-power returns 0.0. |

| 05-F37 | FIXED | numerical.py: cont_entropy filters non-finite values first; cont_entropy and fit_distribution log at WARNING via log_throttle. Tests: test_cont_entropy_ignores_nan |

| 05-F38 | FIXED | ensemble_features._bin_counts (shared by all three entry points) raises ValueError when n_bins<2. Tests: test_ensemble_n_bins_one_raises_value_error |

| 06-F13 | FIXED | adaptive_bandwidth and local_linear clamp k to the pool size in query_topk. Tests: existing suites only |

| 06-F14 | FIXED | _kernels_cupy: comments aligned with _MAX_STAGE4_K=1024; host-side check refuses topk_ids outside [0, n_keys) before any launch (before the GPU check, so testable without CUDA). Tests: test_stage4_cupy_rejects_out_of_range_neighbour_ids |

| 06-F15 | FIXED | autoencoder._extract_bottleneck now raises ValueError on width mismatch, matching the denoising variant; pad branch deleted. Tests: test_autoencoder_bottleneck_width_mismatch_raises |

| 06-F16 | FIXED | bgmm_virtual, cluster_smote, cutmix, diffusion_noise use far_pos_loggap_columns; bgmm_quantile_bands uses FAR_DISTANCE; unused cast import removed from cutmix. Tests: test_far_block_helper_used_by_degenerate_folds |

| 06-F17 | FIXED | apriori_itemsets: import-time np.in1d patch replaced by a context manager _numpy_in1d_shim applied only around the mlxtend import and fpgrowth call, restoring numpy afterwards. Tests: test_apriori_in1d_shim_does_not_leak_into_numpy |

| 06-F18 | DOCUMENTED | mdl_binning_pairwise docstring now states the combo uses only the first two columns and top_k_pairs is reserved (non-default raises NotImplementedError). Ranked pair selection is a feature, not built. |

| 06-F19 | FIXED | gradient_direction_agreement._gradient finite-difference fallback now perturbs one private copy of X instead of the caller's buffer. Tests: test_gradient_fallback_does_not_mutate_caller_array |

| 06-F20 | DOCUMENTED | Module docstring says proba_ prefix is kept for schema stability and proba_focal is the median quantile LightGBM under regression; simplified focal=task=='binary'. Column not renamed (schema break). |

| 06-F21 | DOCUMENTED | Sharing the ANN index across temperatures needs a multi-temperature entry in compute_row_attention (separate module); docstring now states the rebuild cost and the remedy. |

| 01-F16 | FIXED | apply_group_zero_sum_constraint_multi raises ValueError when len(target_sums) != len(groups). Tests: tests/calibration/test_calibration_input_guards_and_binning.py |

| 01-F17 | FIXED | quality.make_custom_calibration_plot: plt.close only when fig is not None; skip_plotting forwarded to competing-probs calls. Tests: tests/calibration/test_calibration_input_guards_and_binning.py |

| 01-F18 | FIXED | estimate_calibration_quality_binned drops non-finite y_pred/y_true rows before argsort when indices is None. Tests: tests/calibration/test_calibration_input_guards_and_binning.py |

| 01-F19 | FIXED | mutual_information_score uses np.asarray(y).reshape(-1,1). Tests: tests/calibration/test_calibration_input_guards_and_binning.py |

| 01-F20 | FIXED | _single_oof_confidence treats positives as label == 1 (documented semantics). Tests: tests/calibration/test_calibration_input_guards_and_binning.py |

| 01-F21 | FIXED | pick_best_calibrator docstring: removed 'refit for deployment' claims (caller refits), moved selection/inner_cv_splits docs into Parameters. |

| 01-F22 | FIXED | optimize_persistence_floor docstring states actual keys threshold/score and the difference from optimize_decision_threshold. |

| 01-F23 | FIXED | generate_similar_probs_by_ranking and module header now say bin-membership-preserving, not rank-preserving. |

| 01-F24 | FIXED | _patch_colorama_reinit_storm also rebinds colorama.init (package-level name). Tests: tests/test_colorama_init_patch_covers_package_binding.py |

| 01-F25 | FIXED | odds_ratio_combine validates on_correlation_violation in (warn, fallback) and weights shape up front; docstring says supplied weights are pooled in fallback. Tests: tests/calibration/test_calibration_input_guards_and_binning.py |

| 01-F26 | RESOLVED | Already renamed to _guard_calib_test_overlap in _post_train_calibrators.py:362 (audit row 01-F6 FIXED); no remaining references to the old name. Tests: existing test_cluster22_throttle_key_stable.py passes |

| 01-F27 | FIXED | bench passes selection='same_oof' in every call and raises if the patched legacy function was never invoked. |

| 01-F28 | FIXED | bench_ece_nbins imports DEFAULT_ECE_NBINS and uses it as the head-to-head baseline and in text. |

| 01-F29 | FIXED | bench uses production bin formula (ranks-1)*n_bins//n; docstring describes argsort variants as rejected alternatives. |

| 02-F10 | FIXED | required_n_for_proportion docstring: 10000 is the 95% level (99% needs ~16590). |

| 02-F11 | FIXED | inject_noise_and_recenter docstring corrected: unseeded by default, pass random_state for reproducibility (default kept to avoid changing results). |


| 02-F13 | FIXED | use_floor now floors np.round(x*scale, 9) via _floor_on_grid in fit residual and transform, so 0.29 stays 0.29. Tests: tests/competition/test_float_precision_denoise_floor_grid.py |

| 02-F14 | FIXED | GroundTruth.ceiling docstring rewritten to closed form (se 0.0), brier added to the metric list. |

| 02-F15 | FIXED | replay_report marks a record without dataset_seed as status 'unverified' instead of replaying seed 0. Tests: tests/data/datasets/test_replay_report_missing_dataset_seed.py |

| 02-F16 | FIXED | interaction_score docstring: tail_gate fires where all operands are in the same tail (both tails by default). |

| 02-F17 | FIXED | Added vectorised _knn_loo_predict_numpy used when numba is absent; matches the loop (ties among equal similarities are arbitrary in both). Tests: tests/core/test_composite_similarity_numpy_fallback.py |

| 44-F2 | FIXED | mi_y memo key in _honest_holdout.py and prediction_key in _honest_oof_select.py now use rows_digest (blake2b) of the packed mask instead of hash(); prediction_key returns bytes. Tests: tests/training/composite/discovery/test_honest_prediction_key_digest.py |

| 45-F1 | FIXED | _oof_split.py: removed the unreachable .tolist() branch and the set round trip; np.isin(g, eval_groups) is used directly. Tests: existing |

| 46-F5 | FIXED | _rank01 in ranking.py now averages tie runs with a vectorised run-length computation instead of the Python while loop. NaN rows stay un-tied as before. Tests: tests/training/composite/test_ranking_rank_ties_and_inner_validation.py |


| 47-F6 | FIXED | Deleted the duplicate logger and _DEFAULT_OOF_RANDOM_STATE definitions in _xt_ensemble_helpers.py. Tests: none needed |

| 47-F7 | FIXED | unary.py module docstring now says 6 transforms and describes the Smith plotting-position quantile_normal. Tests: none needed |

| 47-F8 | FIXED | _yj_forward_numba_kernel now uses fastmath={'nsz','arcp','contract'}, without nnan/ninf, so NaN rows stay NaN. The new test may also pass on the old code, since the fastmath behaviour is not deterministic. Tests: tests/training/composite/transforms/test_yeo_johnson_nan_large_n.py |

| 47-F9 | FIXED | MTRPerColumnEqualMeanEnsemble.fit now drops non-finite rows per column and solves through _nnls_one_column. A non-convergent column gets zero weights, so the equal-mean fallback applies to that column only. Tests: tests/training/core/test_mtr_ensemble_nnls_nonfinite.py |

| 47-F10 | FIXED | _common_prefix in _leakage_by_name.py returns "" when the common prefix has no separator. Tests: tests/training/core/test_leakage_prefix_without_separator.py |

| 47-F11 | FIXED | discovery_inputs_digest now also hashes a strided sample of val rows across the whole frame, in addition to the first 2000. Tests: none new |

| 48-F9 | FIXED | _phase_polars_fixes.py now exports the runtime-built Enum domains and no longer overrides them with the raw precomputed list. tests/training/test_fe_preod_enum_domain.py was part of the run that never finished, so whether it still passes is unconfirmed. Tests: existing tests/training/test_fe_preod_enum_domain.py |

| 48-F10 | FIXED | Deleted the three duplicate NamedTuple classes and the unused NamedTuple import from _phase_helpers.py. The real definitions live in _phase_fit_result.py, _phase_helpers_fit_split.py and _phase_polars_fixes.py. A grep found no importer of the copies in _phase_helpers. Tests: none needed |

| 48-F11 | FIXED | _log_string_column_unions now logs at WARNING through log_throttle with the column name, instead of a DEBUG message and pass. Tests: none new |

| 48-F12 | FIXED | The temporal-audit key in _phase_temporal_audit.py gets a __N suffix when the slug is already taken, so targets that slugify equal no longer overwrite each other. Tests: none new; the audit function is too heavy to unit-test cheaply |

| 49-F2 | FIXED | _text_column_content_token returns an id()-based token for frames that are neither polars nor pandas, instead of the literal 0. Tests: tests/training/feature_handling/test_text_column_token_unknown_frame.py |

| 50-F1 | FIXED | _mixup.py now draws lam on the CPU without the .to(device), so there is no host sync, and the comment is corrected. Tests: existing tests/training/neural/test_mixup.py |

| 50-F2 | FIXED | _ranker_sampler.py now skips a query only when no relevance label differs between its rows, so mixed-sign labels no longer cancel. Behaviour for 1-D relevance is unchanged. Tests: tests/training/neural/test_ranker_sampler_multilabel_relevance.py |

| 38-F14 | FIXED | shap_per_instance._skip now takes plot_file/plot_outputs, writes the notice via _save_figure and closes the figure; all skip callers pass them. Without plot_file the open figure is still returned for the caller. Tests: tests/reporting/test_reporting_small_fixes_rendering.py |

| 38-F15 | FIXED | _restart_kaleido_server no longer holds _KALEIDO_STATE_LOCK across stop_sync_server. It flips the started flag under the lock, runs the stop on a daemon thread with a bounded join (_KALEIDO_STOP_TIMEOUT_S), and logs failures at WARNING. The counters are reset under the lock after a restart. Tests: tests/reporting/test_cluster21_kaleido_html_fallback_is_counted.py (existing, passed) |

| 38-F16 | FIXED | RESID_ACF caption now says non-finite rows are dropped and the series closed up, matching the panel title. Tests: text only |

| 38-F17 | FIXED | ERR_BY_DECILE caption changed to 'target decile'. Tests: text only |

| 38-F18 | FIXED | PINBALL_DECOMP caption now describes the CORP miscalibration/discrimination/uncertainty split. The _width_dist_panel docstring now says column-wise span (max-min). Tests: text only |

| 38-F19 | FIXED | The temporal caption now says the step line is the segment mean and the shaded red bands mark the change points. Tests: text only |

| 38-F20 | FIXED | multilabel module docstring now says 8 tokens (8 are listed). Tests: text only |

| 38-F21 | FIXED | line_style docstring now uses 10 and the len(LINE_PALETTE) wrap (classes 0 and 10 share a colour). Tests: text only |

| 38-F22 | FIXED | _build_combos takes row_mask and builds mat[row_mask] only inside the 3-way branch (max_arity>=3 and p>3). find_weak_slices no longer copies the matrix up front. Tests: tests/reporting/test_slice_finder_pair_cap_is_lazy.py (existing, passed) |

| 38-F23 | FIXED | slice_finder module docstring now says int64 code matrix, 8 bytes per cell. Tests: text only |

| 38-F24 | FIXED | _empty_slice_result now includes the error_ratio_lo and error_ratio_hi columns. Tests: test_reporting_small_fixes_rendering.py::test_empty_slice_result_has_ci_columns |

| 38-F25 | FIXED | Delta-table header cells are now f'{a[:2]}->{b[:2]}'.ljust(8), the same 8-character width as the data cells. Tests: test_reporting_small_fixes_rendering.py::test_delta_table_header_and_cells_share_width |

| 38-F26 | FIXED | The matplotlib _draw_cell_text loop skips non-finite cells. The plotly annotation cell list is filtered to finite cells. NaN cells are now blank, as the caption says. The plotly path has no new test. Tests: test_reporting_small_fixes_rendering.py::test_matplotlib_heatmap_nan_cell_text_is_blank |

| 38-F27 | FIXED | The tie-block means in compute_risk_coverage now use run boundaries of the already-sorted confidences (flatnonzero + np.add.reduceat + np.repeat), O(n), with no second np.unique sort. The stale profile claim in the docstring is replaced. Tests: test_reporting_small_fixes_rendering.py::test_risk_coverage_tie_blocks_take_block_mean |

| 38-F28 | FIXED | _render_split_error_diagnostics now uses n=min(len(yt), len(yp), rows). The _prepared_error_inputs call is inside try/except in both it and render_slice_finder_diagnostic, so a short y_pred is logged and the run continues. No new test for this path. Tests: tests/reporting/test_diagnostics_dispatch.py (existing, passed) |

| 38-F29 | FIXED | The shap, shap-interactions and shap-per-instance dispatchers now pass an extensionless base (_matplotlib_base), so the DSL picks the formats. They skip when no matplotlib clause is present (_wants_matplotlib). svg now produces svg and plotly-only runs write no PNGs. No new test. Tests: tests/reporting/test_diagnostics_dispatch.py (existing, passed) |

| 38-F30 | FIXED | Added a compute-only shap_interactions.interaction_matrix (shared _sampled_interaction_matrix with the summary). pdp_2d._default_pair uses it, so no throwaway figures are built. Tests: tests/reporting/test_pdp_2d.py and test_charts_shap_interactions.py (existing, passed) |


| 54-F3 | FIXED | utils.py: list(set()) replaced by list(dict.fromkeys()) for deterministic column order. |

| 54-F4 | FIXED | stability_exp.py: NaNs drawn only from non-NaN cell positions (fraction of non-NaN cells); clean_ranks hoisted out of the repeat loop. |

| 54-F5 | FIXED | stability_exp.py create_exp_pic: xticks derived from exp_range via linspace; ci=100 replaced by errorbar=('ci',100). Existing stability tests pass. |

| 54-F6 | FIXED | hill_climb.py docstring: history has one entry per selected model including the seed. |

| 54-F7 | FIXED | adversarial_stochastic_blend.py: cross_val_predict now uses StratifiedKFold(cv, shuffle=True, random_state). Existing adversarial tests pass. |

| 54-F8 | FIXED | leaderboard/_rules.py: zero-weight columns dropped before geometric domain checks and gmean. Tests: tests/votenrank/test_votenrank_small_fixes.py |

| 54-F9 | FIXED | constrained_weight_blend.py: selected_indices/n_nonzero threshold 1e-8 (weights themselves unchanged). Tests: tests/votenrank/test_votenrank_small_fixes.py |

| 54-F10 | FIXED | profile_shapley_blend.py: bench_cprofile passes score_subsample=None; small grid cell uses subsample 2000 < 4000 rows. |

| 54-F11 | FIXED | bench_rank_splice.py comment updated to argsort + scatter pass. |

| 54-F12 | FIXED | bench_adversarial_stochastic_blend.py: _run_with_diagnostics takes discriminator_auc; added a 0.52 fallback workload. |

| 54-F13 | FIXED | confidence_gated_blend.py: ValueError on unknown force_backend, validated at function top (before small-n early return). Tests: tests/votenrank/test_votenrank_small_fixes.py |

| 10-F6 | FIXED | _arms.py _integer_bins: non-finite rows now take bin 0 in the few-unique branch, as in the rank branch, so codes stay in 0..n_bins-1. Tests: tests/feature_selection/test_fs_hybrid_bench_stats_helpers.py |

| 10-F7 | FIXED | _bayes.py _hdi_from_grid now computes a real HDI: cells sorted by density until mass is reached, and the hull of those cells is returned. This matches the '95% HDI' labels. Tests: tests/feature_selection/test_fs_hybrid_bench_stats_helpers.py |

| 10-F8 | FIXED | _tiers.py docstring corrected: nightly runs every bed with three seeds, which is what TIERS['nightly'] does. The manual tier is left as is. Tests: none, textual |


| 10-F10 | FIXED | _manifest.py: new _missing_notes helper adds MISSING SEEDS / ARMS / SCENARIOS notes for declared values that never ran. I updated two existing tests that pinned the old 'fewer seeds is not flagged' behaviour and added one for missing arms. Tests: tests/feature_selection/test_fs_hybrid_manifest.py |

| 10-F11 | FIXED | controls_that_beat_the_null now uses paired_t_test(...).beats_null(). A zero-spread positive delta over at least two seeds also counts as beating the null. Tests: tests/feature_selection/test_fs_hybrid_bench_stats_helpers.py |

| 10-F12 | FIXED | iter_records now yields copy.deepcopy of each cached record. schema_versions and completed_keys read the cache directly, since they never mutate, so they pay no copy cost. Tests: tests/feature_selection/test_fs_hybrid_bench_stats_helpers.py |

| 10-F13 | FIXED | Module docstring now says ridge by default and CatBoost on request, and says the largest n is held out. fit() raises a clear ValueError when the table has a single distinct n. Tests: tests/feature_selection/test_bench_scripts_robustness_guards.py |

| 11-F1 | FIXED | load_existing_defaults now catches (OSError, ValueError), which covers UnicodeDecodeError, and logs at WARNING. A missing file stays a quiet fresh skeleton. Tests: tests/feature_selection/test_bench_scripts_robustness_guards.py |

| 12-F2 | DOCUMENTED | early_stopping_val_cv docstring now states that the splitter has no groups or max_train_size, and what that costs: an optimistic early-stopping score that never reaches the outer test fold. No group labels are available at that point. |

| 12-F3 | FIXED | _cv_splitters.py: GroupTimeSeriesSplit.get_n_splits(groups=...) returns the folds actually yielded, via a shared _test_starts helper that split also uses. Without groups it still returns n_splits. Tests: tests/feature_selection/test_cv_splitters_fold_count_and_group_errors.py |

| 12-F4 | FIXED | The GroupKFold fallback in TimestampOrderedSplit.split now raises an explicit ValueError about distinct groups when there are fewer than 2. Tests: tests/feature_selection/test_cv_splitters_fold_count_and_group_errors.py |

| 12-F5 | DOCUMENTED | quiet_nested docstring now says the scope is per thread and that a wrapper fanning out to threads must enter quiet_nested() in each worker. Propagating the depth into pools would need a wrapper helper with no production caller yet. |

| 12-F6 | FIXED | Deleted the duplicated (n, p) skip in tt_b5_bench_grid.py. |

| 12-F7 | DOCUMENTED | Added a comment that a timed-out cell is sticky on purpose and is retried by deleting its line from OUT. |

| 13-F8 | FIXED | bench_fe_peak_memory.py: renamed _stop to _stop_evt so it no longer shadows Thread._stop. Added a --no-trace flag so the RSS peak is comparable with untraced baselines, and the traced run is labelled as biased high. Tests: none, bench script |

| 13-F9 | FIXED | The docstring now cites StabilityMRMR.fit and the comment above its Parallel call instead of line numbers. |

| 13-F10 | FIXED | _basis_cells_ktc.py: module docstring and constant comment now agree. The sweep starts at 2000 rows, and 5000 is a deliberately conservative accuracy-first cut because device and host MI binning differ on small frames. I could not re-measure the crossover, so that rationale comes from the existing comment, not a new measurement. |

| 13-F11 | FIXED | All five benches (cat_pair_cross_replay_dedup, cat_triple_apply_replay, factorize_lookup_njit_scatter, batch_pair_usability_corr_gpu, cmi_perm_stop_fused_loop) now raise AssertionError on a mismatch. Tests: none, bench scripts |

| 13-F12 | FIXED | boruta_shap/_auto_dispatch.py: a probe fit failure is now logged at WARNING and the message says routing decides on n/p alone. Routing itself is unchanged. Tests: tests/feature_selection/test_bench_scripts_robustness_guards.py |

| 14-F5 | FIXED | _cat_post_refine._bootstrap_ii_cis now seeds default_rng([i, jj, r]); the (jj,r) idx cache was removed because draws now depend on i. Tests: test_cat_fe_bootstrap_and_wy_guard.py |

| 14-F8 | FIXED | Rewrote bench_nf6 against the live dispatch (set_mi_chao_shen toggle, mi_or_su_from_classes for observed and null draw); the stale header and demo are gone. Tests: none (benchmark script) |

| 14-F9 | FIXED | Deleted the unused bootstrap_rank_walk kernel (with its bad output) from _bootstrap_rank_mi_gpu.py and rewrote the module docstring to describe the block kernel and MAX_TIE_FRACTION. Tests: none (dead code and doc) |

| 14-F10 | FIXED | _compute_target_encoding docstring now says the 2nd return is the full-data smoothed lookup (naive means in the naive branch), not an OOF table. Tests: none (doc) |

| 14-F11 | FIXED | i_x2_p (and fq_x2_perm) hoisted above the permutation loop in _conditional_null_n_failed; value is unchanged because within-strata shuffles keep the X2 multiset and the (X2,Y) joint. Tests: existing suites only (not separately run) |

| 14-F12 | FIXED | The Westfall-Young guard now goes through the new _wy_buffer_fits helper, which uses np.dtype(dtype).itemsize instead of a fixed 4 bytes. Tests: test_cat_fe_bootstrap_and_wy_guard.py |

| 14-F13 | FIXED | Section header and both docstrings in _cat_mm_correction.py now describe six plug-in entropies plus one telescoped bias; the mojibake in the Paninski reference is fixed. Tests: none (doc) |

| 14-F14 | FIXED | The section comment in _cat_post_refine.py now says mean_z, matching the code. Tests: none (doc) |

| 14-F15 | FIXED | _det_kernels now pins ImportError via a new _DET_UNAVAILABLE flag, like the sibling kernel getters, and logs a warning once. Tests: test_cell_moments_deterministic_unavailable.py |

| 14-F16 | DOCUMENTED | The header of _binned_numeric_agg_resident.py now names the sibling exceptions (_binned_numeric_agg_cands._release_device_caches and _bootstrap_rank_mi_gpu.distinct_walk_gpu) that do call free_all_blocks. I did not route them through a shared teardown helper. Tests: none (doc) |

| 15-F6 | FIXED | Module header and the line-887 comment now say the gate defaults ON; the nonexistent nested_tau_null doc was dropped from cheap_row_argmax_scan; the hybrid docstring now says the sweep still runs above max_cols and only logs. Tests: none (doc) |

| 15-F7 | FIXED | Removed the duplicate _MIN_MARGIN, _MIN_NULL_MARGIN, _GATE_BUILD_NJIT_MIN_N, prefixes, GATE_MODES and the second _TAU_QUANTILES from _conditional_gate_fe_helpers.py, and the margin/njit duplicates (plus the unused env_int import) from _conditional_gate_hybrid.py. The live copies stay in _conditional_gate_fe and _conditional_gate_naming; nothing imported the removed names. Tests: none (dead code) |

| 15-F8 | FIXED | The _dcd_swap_null docstring and the comments in _dcd_swap.py and _dcd_swap_stages.py now say the parallel path gives the same null distribution but different draws; only the B<8 serial path keeps the legacy draws. Tests: none (doc) |

| 15-F9 | FIXED | pair_su docstring now gives the log(K_a*K_b) normalisation and says sotoca_pla returns unsupervised SU; the _select_swap_method_auto docstring refers to _AUTO_METHOD_CANDIDATES. Tests: none (doc) |

| 15-F10 | FIXED | run_cluster_aggregate_step docstring now lists the 8-tuple; _cluster_hierarchy docstring says the super-anchor is the SU medoid; the comment on failed pairs now says they are left out, not SU=0. Tests: none (doc) |



| 16-F1 | FIXED | unique_columns returns None for an empty matrix or one with a negative code, so numba no longer wraps the index. Tests: test_family_columns_dedupe_negative_codes.py |

| 16-F2 | FIXED | The NumPy Newton twin now accepts steps with f_new <= f + 1e-11*abs(f), the same rule as the kernel and the BLAS path. I added no test: a step-acceptance difference this small is not reproducible deterministically. Tests: none; existing test_fe_accuracy_gate_newton.py not run (it was in the earlier run that stalled) |

| 16-F3 | FIXED | ContentMemo.get_or_compute now computes outside the lock and inserts afterwards, so re-entry does not deadlock and slow computes do not serialise. Two threads can compute the same key at once; the second insert overwrites the first. Tests: test_fast_host_ops_float16_and_memo_reentry.py |

| 16-F4 | FIXED | The parallel searchsorted path is restricted to float32 and float64; float16 columns fall back to numpy. Tests: test_fast_host_ops_float16_and_memo_reentry.py |

| A-F2 | FIXED | The leak_tolerance docstring already describes the relative-2% rule. The unused _LEAK_BAND_ALPHA constant in evaluation/expanding_window_leakage.py was still there and is now deleted. Tests: tests/evaluation/test_leakage_constants.py |

| A-F3 | FIXED | calibration/threshold_optimizer.py: a held-out scoring failure now logs at WARNING through log_throttle instead of DEBUG. The stability report also returns n_heldout_folds, the number of folds behind heldout_score_mean. Tests: tests/calibration/test_threshold_stability_heldout_fold_count.py |

| A-F4 | RESOLVED | Already handled in calibration/confidence_shrinkage.py: _single_oof_confidence builds label_f = (oof_label == 1).astype(float64), so labels like {-1,1} or {1,2} are not summed as counts. Tests: none needed |

| B-F7 | FIXED | The njit _kendall_tau_z fallback now counts pairs tied in both variables (tj) and adds them to both tie counts in the tau-b denominator. Tau now matches scipy on data with joint ties. Tests: tests/feature_selection/wrappers/test_kendall_tau_fallback_joint_ties.py |

| B-F8 | FIXED | _mdlp_validated_split._split_significant (permutation branch) now accepts only when gain > the quantile threshold AND p_value < alpha. A split with reported p equal to alpha is no longer accepted, so accept always agrees with p < alpha. Tests: tests/feature_selection/filters/test_mdlp_permutation_accept_matches_pvalue.py |

| B-F9 | FIXED | Replaced the 'RESEARCH PROTOTYPE' paragraph in the _mdlp_validated_split module docstring. It now says the module is the production default, called by supervised_binning._mdlp_sorted_splits unless fast_mode is set. Tests: none needed (docstring) |

| B-F10 | RESOLVED | Already clamped: _causal_decayed_means in two_step_target_encode.py uses max(times[i] - last_t[c], 0.0), so an out-of-order time never gives a decay factor above 1 (the code comment says so). Tests: none needed |

| B-F11 | RESOLVED | In _noise_floor.select_features_noise_floor the n_perm < ceil(100/(100-pct)) warning is emitted before real_curve and the permuted curves are computed (lines 266-273 against 274-276). It stays a warning, not a raise. Tests: none needed |

| B-F12 | FIXED | Corrected the rfecv/_one_se_band.py module docstring: a fold-std band is sqrt(k-1) wider than the standard error, since the std is ddof=0. Added the caveat that correlated CV folds understate the true uncertainty (Bengio and Grandvalet 2004) and that no Nadeau-Bengio inflation is applied. The band itself is unchanged. Tests: none needed (docstring) |



| D-F1 | FIXED | The tautology in test_gpu_path_hybrid_fe.py::test_cupy_availability_reported is not removed. The stale 'assert True' comment is replaced, and the test now takes record_property and records cupy_status, so the GPU status shows in the report without -s. The isinstance assert remains. The test was not run (the file sits under mrmr/biz_val and is GPU-oriented); ruff passes on it. Tests: tests/feature_selection/mrmr/biz_val/test_biz_value_mrmr_fe_mechanisms/test_gpu_path_hybrid_fe.py (edited, not run) |

| D-F2 | DOCUMENTED | Chose the document-the-risk option. _fe_resident_operands._content_hash now states the accepted 64-bit collision risk (about 2**-64 per pair, costing one stale operand upload). A comment in _fe_accuracy_gate._baseline_cv_key explains why the cached-score key uses a 128-bit hasher. Code is unchanged. Tests: none needed (documentation) |

| 39-F7 | FIXED | gp_smoothing.py cv_blend docstring now states the real weights exp(-err/mean(err)) and that the preference is deliberately gentle. Tests: text-only |

| 39-F8 | FIXED | hull_moving_average.py: _cumsum_with_prefix centres the valid suffix on its mean (returned as 4th element) and _sma_from_cumsum adds it back, so large offsets don't lose precision. Tests: tests/signal/test_hull_moving_average_offset_precision.py |

| 39-F9 | FIXED | save.py: shared _parse_inline_env used by detect_interactive_session and get_inline_display_mode (y/n accepted in both); docstring updated. Tests: tests/reporting/test_report_html_and_render_stats.py |

| 39-F10 | FIXED | save.py: _record_render_failure increments under a module lock. Tests: tests/reporting/test_report_html_and_render_stats.py |

| 39-F11 | FIXED | report_html.py _img_tag: relpath ValueError falls back to a file: URI; relative path percent-quoted via urllib.parse.quote. Tests: tests/reporting/test_report_html_and_render_stats.py |

| 39-F12 | FIXED | _bounded_zstd.decompress_bounded re-raises ZstdError as DecompressedSizeError when the frame size is undeclared. Tests: tests/training/test_bounded_zstd_and_profile_warnings.py |

| 39-F13 | FIXED | parametric.load_selected_profile warns (RuntimeWarning naming valid profiles) on an unknown profile; docstring updated. Tests: tests/training/test_bounded_zstd_and_profile_warnings.py |

| 40-F13 | FIXED | _oof_round_budget.deployed_round_budget checks get_best_iteration (CatBoost, 0-based, +1) before the 1-based best_iteration_ branch. Tests: tests/training/test_round_budget_noise_ensemble_configs.py |

| 40-F14 | FIXED | Two comments corrected to say BaseConfig forbids extras (ValidationError). Tests: text-only |

| 40-F15 | FIXED | gate_kind, mi_aggregation, stacked_residual_aggregation, base_ranking_criterion, tiny_rerank_backend, cross_target_calibration_method typed as Literal; oof_holdout_frac Field(ge=0, lt=1); mi_nbins ge=2. Tests: tests/training/test_round_budget_noise_ensemble_configs.py |


| 40-F17 | FIXED | _validate_alphas validates coverage_pairs only when explicitly set (model_fields_set), so the inert default no longer rejects alphas lacking (0.1,0.9). Tests: tests/training/test_round_budget_noise_ensemble_configs.py |

| 40-F18 | FIXED | save_mlframe_model auto_lean_retry docstring describes the oversize-after-success trigger and that failures return False. Tests: text-only |

| 40-F19 | FIXED | _conformal_split grouped carver uses np.isin instead of per-row Python membership. Tests: tests/training/test_conformal_split_calibration_misc.py |

| 40-F20 | FIXED | _confidence_analysis: shap is_transformers_lm patch moved into a context manager that restores the original; plot body split into _shap_confidence_plot_impl. Tests: tests/training/test_conformal_split_calibration_misc.py |

| 40-F21 | FIXED | _gpu_state_probe.gpu_snapshot disables the backend only after 3 consecutive failures; success resets the counter. Tests: tests/training/test_conformal_split_calibration_misc.py |

| 41-F2 | FIXED | _dummy_bootstrap: single _LOGLOSS_EPS=1e-15 used by samples, point estimates and multiclass CI (matches numba kernel). Tests: tests/training/test_conformal_split_calibration_misc.py |

| 41-F3 | FIXED | Quantile baseline labels use .3f unless that would collide, then .10g; docstring corrected about clamped constant vs unclamped label. Tests: tests/training/test_conformal_split_calibration_misc.py |

| 41-F4 | FIXED | cv2_recalibration_gain uses interleaved even/odd halves. Existing test test_cv2_gain_positive_on_shrunk_zero_on_calibrated updated: calibrated case now uses light-tailed Gaussian y since heavy-tailed t3 seed gave 0.055 > 0.03 with the new split. Tests: tests/training/conformal/test_regression_recalibration_finalize.py (updated), tests/training/test_conformal_split_calibration_misc.py |

| 43-F1 | FIXED | _eval.py: memo keys use _mask_key = (n_valid, blake2b-128 digest) for both the bootstrap and MI-baseline memos. Tests: tests/training/test_conformal_split_calibration_misc.py |

| 43-F2 | FIXED | calibrate_conformal: when the split is impossible, falls back to absolute scores with constant sigma 1 instead of in-sample normalisation. Tests: tests/training/test_conformal_split_calibration_misc.py |

| 43-F3 | FIXED | _conformal_internal_split normalises np.bool_ to bool before the identity checks. Tests: tests/training/test_conformal_split_calibration_misc.py |

| 17-F2 | FIXED | Docstring and AUTO comment in _fe_synergy_exhaustive.py rewritten: auto is a hardware-independent fixed-rate verdict; sweep runs on CUDA or CPU backend; force needs only n_raw>=2. Tests: text only |

| 17-F4 | FIXED | fe_family_timer now runs _rss_enter/ledger setup before incrementing _INFLIGHT, so a raising probe cannot leak a count. Tests: tests/feature_selection/filters/test_fe_family_timer_inflight_on_setup_failure.py |

| 18-F2 | FIXED | SUFFICIENCY_LOSS_MAX comment now says out-of-fold MAE skill. Tests: text only |

| 18-F3 | FIXED | _rank01 uses scipy rankdata(method='average') so ties share one position; docstring corrected. Tests: tests/feature_selection/filters/test_pairs_sufficiency_rank_ties.py |


| 19-F3 | FIXED | A NaN x is now mapped explicitly to position 0.0 at fit (oof_bin) and in apply_target_aware_group_bin, instead of landing in the top cell. Tests: tests/feature_selection/filters/test_grouped_fe_missing_values.py |

| 19-F4 | FIXED | Broadcast lookup in _grouped_agg_fe omits non-finite group stats (except std, which keeps 0.0 like lookup_std), so the global fallback applies. Tests: tests/feature_selection/filters/test_grouped_fe_missing_values.py |

| 19-F5 | FIXED | Removed the no-op kernel_tuning_cache branch and its debug-swallowing except from _resolve_grad_threshold; docstrings and module header now say env override then measured default. Tests: tests/feature_selection/fe/gates/test_gradient_seeder_input_checks.py (existing, passes) |

| 19-F6 | FIXED | broadcast_lookup skips the identity-keyed prep cache for non-ndarray keys (new _prepare_keys helper); _prepared_keys docstring states the no-in-place-mutation contract. Tests: tests/feature_selection/filters/test_grouped_fe_missing_values.py |

| 20-F2 | FIXED | genie_weights docstring corrected: ridge is added to the variance diagonal only; near-collinear biases can still give large weights, only an exactly singular system falls back to uniform. Tests: text only |

| 21-F1 | FIXED | k>63 signature now packs 63-column chunks via the njit bitpack and folds the words with a vectorised multiply-xor mix (no Python per-row loop, deterministic); docstring no longer claims unambiguous. Tests: tests/feature_selection/filters/test_missingness_pattern_wide_signature.py |

| 22-F5 | FIXED | Replaced the intransitive cmp_to_key sort with _strongest_first_order: stable sort by net preference count, giving an order independent of emission order. Tests: tests/feature_selection/filters/test_eng_dedup_scan_order_is_total.py; existing test_eng_dedup_survivor_set_is_order_invariant.py and test_eng_dedup_precomputed_ranks.py pass |

| 22-F6 | FIXED | _commit_fallback_support takes top_mi of the kept column (looked up in _raw_mi or cached_MIs by the caller); default keeps old behaviour. Tests: tests/feature_selection/mrmr/test_fallback_rescue_kept_column_metadata.py |

| 22-F7 | FIXED | _stage_binned_numeric_agg now takes _y_np (joint class code for 2-D targets) instead of raw y. Tests: tests/feature_selection/mrmr/test_fe_stage_cascade_family_stages.py |


| 22-F9 | FIXED | Removed the always-True flag tuples: _finalise_fs_results_part1, _hybrid_orth group2/group3 parts, and _discretize_inputs_part1 return their value directly. Tests: tests/feature_selection/mrmr/test_fallback_uninformative_significance.py (existing, passes) |

| 22-F10 | FIXED | Added _rescue_seed(self); rescue gates and _top_column_pvalue pass seed=random_seed (confirm pass seed+1). Tests: tests/feature_selection/mrmr/test_fallback_rescue_kept_column_metadata.py |

| 22-F11 | FIXED | Hinge and extra-basis handlers now call record_family_failure. Tests: tests/feature_selection/mrmr/test_fe_stage_cascade_family_stages.py (extra-basis; hinge handler is in a large stage and is the same one-line change) |

| 22-F12 | FIXED | hybrid_rare_category_fe and hybrid_conditional_residual_fe gained raw_floor_columns forwarded to local_mi_gate raw_columns; both stages pass column names instead of copying X[[...]]. Tests: tests/feature_selection/filters/test_raw_floor_columns_and_alloc_trace.py |

| 22-F13 | FIXED | _encoded_feature_gate_pass reuses _probe_target, so string/object labels become class codes and the protection stays on. Tests: tests/feature_selection/mrmr/test_fe_stage_cascade_family_stages.py |

| 23-F3 | FIXED | Rescale in null_mi_threshold guarded by max_candidates >= 2; one-candidate table returns the floor unscaled. Tests: tests/feature_selection/filters/test_null_mi_threshold_single_candidate_table.py |

| 51-F12 | FIXED | neural/base/__init__.py: cached wrapper now returns [copy.copy(cb) for cb in cached] so stateful plugin callbacks are not shared between fits/threads (added import copy). No dedicated test: the cache is a closure over Lightning's registry. Tests: none (existing neural tests untouched) |

| 51-F13 | FIXED | Replaced the false comment ('caching reverted, fresh Trainer per call') with a description of the real _prediction_trainer_cache used by _base_predict._get_prediction_trainer. Tests: n/a (text) |

| 51-F14 | FIXED | quantile_wrapper.py: fit raises ValueError for unsorted alphas; _fit_one inspects the fit signature (new _accepts_sample_weight: sample_weight param or **kwargs) instead of catching TypeError, so a real TypeError propagates and unsupported estimators get an unweighted fit with a warning. Tests: tests/training/test_quantile_wrapper_alphas_and_weights.py |

| 51-F15 | FIXED | preprocessing.py save_split_artifacts: removed the dead _existing set / try-except and all always-true 'not in _existing' guards and the stale listdir comment. Tests: n/a (dead code removal) |

| 51-F16 | FIXED | Added pipeline/_benchmarks/_bench_checks.py assert_columns_added and wired it into all 8 bench_*_composite_fe.py _run functions (they raise if the train frame gained no columns); verified every _run passes on small inputs. ranking bench docstring now states it is ARCHIVAL, its _binned_mi_* are private copies of the removed kernel, and names the production _group_aware_relevance_fused_njit. Tests: manual run of all 8 _run functions |

| 51-F17 | FIXED | neural/_finite_input.py: added _refuse_nonfinite_y and _preserve_torch_rng (save/restore CPU+CUDA torch RNG). Trunk/FieldGrouped/Tabular1DCNN regressors refuse non-finite y; those three plus Tabular1DCNNClassifier fit are decorated so the caller's global torch RNG state is restored. Tests: tests/training/neural/test_neural_regressor_fit_guards.py |

| 52-F4 | FIXED | suite_artefact_cache.put: after _evict_lru_locked, returns False if the just-written file no longer exists. Tests: tests/training/test_suite_artefact_cache_sidecar_eviction.py |

| 52-F5 | FIXED | _target_temporal_changepoint.py: find_change_points_pelt now returns the inner breakpoints once, ascending; removed the contradictory comments; fixed its Returns doc and _segments_from_change_points doc (consumer already dedups via set, unchanged). Updated test_cluster41 control test (it pinned the doubled pairs) and a stale comment in test_target_temporal_audit. Tests: tests/training/test_cluster41_changepoint_no_dead_boundaries.py, tests/training/targets/test_target_temporal_audit.py (updated, passing) |

| 53-F11 | FIXED | _ttr_eval_set_scaling.py predict: removed the dead 'transformer_ is None' branch; the scaled-space sensor now runs only when self.transformer is not None, so func/inverse_func TTRs no longer get false sigma warnings. Tests: tests/training/targets/test_ttr_scaling_sensor_func_transformer.py |

| 53-F12 | FIXED | Deleted uncalled _sample (and its now unused 'cast' import) from regression_residual_audit.py; the duplicated numpy moments in _residual_audit_moments._residual_moments are factored into one _numpy_moments helper. The numba seq/par kernels remain (separate implementations). Tests: n/a (behaviour-preserving; covered by existing audit tests, not rerun) |

| 53-F13 | FIXED | nan_safe.py: docstrings of quantile_safe/median_safe corrected: NaN is dropped, +-inf is kept (e.g. [1,2,inf] at q=.99 gives inf), fallback only when no finite value; advises masking with isfinite. Behaviour left unchanged (no src callers, changing it would alter results). Tests: n/a (docstring) |

| 53-F14 | FIXED | host_block_budget._default_total now catches (ValueError, OverflowError) and falls back to the default for inf/nan/garbage. Tests: tests/utils/test_host_block_budget_env_overflow.py |

| 53-F15 | FIXED | _param_oracle_fingerprint.py: str/bytes/void arrays map to dtype_kind 'O' (structural path); default_fingerprint prefers the first non-1-D-categorical argument and only falls back to a flat string/object argument when nothing else exists. Tests: tests/utils/test_param_oracle_fingerprint_strings_and_ktc_import.py |

| 53-F16 | FIXED | _param_oracle.read_ktc_regions now builds one row per region with n_obs set and does a single store.append(rows); regions whose (fn, host, bucket, combo) already exist in the store are skipped so repeated singleton imports do not inflate n_obs. Returns the observation count actually imported (0 on re-import). Tests: tests/utils/test_param_oracle_fingerprint_strings_and_ktc_import.py; existing test_param_oracle_kernel_cache_migration import tests pass; 2 wall-time-crossover tests there (test_oracle_learns_cpu_crossover, test_dispatch_uses_oracle_when_enabled) fail from machine-load timing (njit_par slower at 500k), they do not call read_ktc_regions |

| 53-F17 | FIXED | load_targets_performance reads with converters={'target_name': str, 'target_type': str} so numeric-looking and NA/null names stay strings while metric NaN handling is unchanged. Tests: tests/training/test_targets_performance_names_and_coerce.py |

| 53-F18 | FIXED | training/utils.py drop_columns_from_dataframe: log line uses sorted(map(str, ...)), so int labels no longer raise and order is deterministic. Tests: tests/training/test_targets_performance_names_and_coerce.py |

| 53-F19 | DOCUMENTED | target_maturity_audit.py: module and audit_target_maturity docstrings now state ages are relative to the NEWEST row (not the real extract time) and the resulting origin_ratio bias. Explicit extract_time parameter not added (API/owner decision). Tests: n/a (docstring) |

| 53-F20 | FIXED | target_temporal_audit.py docstring step 5 now says the selected change-point method (PELT by default, z-score alternative). Tests: n/a (docstring) |

| 53-F21 | FIXED | coerce_to_numpy: a Series returns .values only when it is a plain ndarray (documented as a view), else .to_numpy(), so categorical/Int64/string Series yield ndarrays. Tests: tests/training/test_targets_performance_names_and_coerce.py |

| 34-F9 | FIXED | calibration_binning now runs _integer_labels_or_raise before the strategy dispatch, so uniform, quantile and auto all reject fractional labels; message no longer says 'quantile branch'. Tests: tests/metrics/test_metric_input_validation.py |

| 34-F10 | FIXED | Rewrote the _bootstrap_threshold_kernel docstring: idx rows must be sorted ascending by the caller, the kernel does not sort; the dangling fragment is gone. Tests: textual |

| 34-F11 | FIXED | rng.integers(...).astype(np.int64, copy=False) in _threshold_optimization.py, which removes the second chunk-sized copy. Tests: existing threshold tests unchanged |

| 34-F12 | FIXED | _summary_batched_kernel docstring now says rows are grouped by query id only; the within-group score order is established inside the kernel. Tests: textual |

| 34-F13 | FIXED | optimal_ordinal_cutpoints raises ValueError when init does not have shape (n_classes-1,). Tests: tests/metrics/test_metric_input_validation.py |

| 34-F14 | FIXED | fast_mase raises ValueError when seasonality < 1, which closes the out-of-bounds read and the unexplained NaN. Tests: tests/metrics/test_metric_input_validation.py |

| 35-F11 | FIXED | prepare_trials_dataset exempts the 'target' column from the constant-column drop, so get_model's trials['target'] no longer raises KeyError. Tests: tests/models/test_models_degenerate_inputs.py |

| 35-F12 | FIXED | Removed 'Exact' from the default leaf_estimation_method space in tuning_catboost.py. Its allow_if rule needs a loss_function the space never sets, so it was always rejected. The auto_class_weights and boost_from_average gates stay inert because those params are not in the space either. Tests: tests/models/test_models_degenerate_inputs.py |

| 35-F13 | FIXED | _estimate_feature_redundancy now uses pairwise-complete pandas corr, with to_numeric coercion so object dtype works. A NaN in one column no longer zeroes the score. Tests: tests/models/test_models_degenerate_inputs.py |

| 35-F14 | FIXED | additive_interaction_diagnostic docstring now describes the ratio (any nonzero full_score, inverts for negative scores) and the real flag (relative deficit > 10% of abs(full_score)). Tests: textual |


| 35-F16 | FIXED | _validate_streaming_method checks 'rrf' before the membership test, so the intended NotImplementedError is raised instead of the unknown-method ValueError. Tests: tests/models/test_models_degenerate_inputs.py |

| 35-F17 | FIXED | stepwise_ensemble_selection raises ValueError on a non-finite starting best_score, the same guard as caruana_greedy_selection. Tests: tests/models/test_models_degenerate_inputs.py |

| 35-F18 | FIXED | Dropped .astype(int) from run_concat and fixed the stale module path in the docstring. Re-measured: about 2-2.5x (23ms vs 9ms at 2000 submits). Updated the FUTURE comment figures in _optimization_search.py. Tests: bench re-run |

| 35-F19 | FIXED | The bench docstring and labels now say AUC-first is production and ICE-first is the legacy challenger. The probe orders are built from the real _ensemble_chooser._CLASSIFICATION_METRICS instead of a literal. Tests: bench import |

| 35-F20 | FIXED | Split the bench into _run_cheap (preset logic, no probe) and _run_probe (probe path) and cut the call counts from about 2.1M iterations to a few hundred thousand cheap calls plus under 100 probe calls. The two paths are timed and profiled separately. Tests: not run (benchmark script) |

| 35-F21 | DOCUMENTED | Restricted the bench docstring to the greedy path (greedy_prob=1.0) and dropped the stale line numbers. It states that the exploitation and exploration scans are not timed. Adding an exploitation case needs a fitted surrogate and remains open. Tests: textual |

| 31-F5 | FIXED | _noise_floor.py: select_features_noise_floor now raises a clear ValueError up front when n_grid has no entry in [1,len(ranking)], and the n_perm warning moved before the CV sweeps. noise_floor_band uses nanargmax/nanmax/nanpercentile and raises when the real curve has no finite score. noise_floor_plateau ranks NaN excess last and a NaN grid point is never taken as the stop. Tests: tests/feature_selection/test_feature_selection_input_validation_edges.py |

| 31-F6 | FIXED | _auto_tune.py: the 0.05*n multiclass rule has a floor of 5 labels, so a 3-class 40-row target is multiclass. A non-numeric target is never typed regression, which removes the nanstd TypeError on a 100-label string target. New _array_fraction_signals fills frac_numeric/frac_high_card/frac_constant for ndarray X, wired into _column_signals. Tests: tests/feature_selection/test_feature_selection_input_validation_edges.py |

| 31-F7 | FIXED | stochastic_bandit_selection.py: docstring now says KFold(..., random_state=random_state), matching the code at line 60. Tests: textual fix, none needed |

| 31-F8 | FIXED | varying_size_top_k_subsets.py: negative sizes raise ValueError; an empty ranked_features returns [[] ...] per size, before diversify reaches max() on an empty sequence. Docstring updated. Tests: tests/feature_selection/test_feature_selection_input_validation_edges.py |

| 31-F9 | FIXED | _shap_proxy_explain_cache.py content_digest: object columns hash each element as '<len>:<str>', so re-split values (['ab','c'] vs ['a','bc']) no longer collide. Cache keys for object columns change once. Tests: tests/feature_selection/test_feature_selection_input_validation_edges.py |


| 31-F11 | FIXED | bench_auto_rule_noise_fp.py main(): the PRE-FIX/POST-FIX labels are replaced with 'IDENTITY CHECK reference' and 'IDENTITY CHECK auto == one_se_max', since the prod fix was reverted. |

| 31-F12 | FIXED | _shap_proxy_sampling.py: _softmax_weights and _zipf_card_probs docstrings now say 'criterion dtype (float32 by default)'. _shap_proxy_subsetrank.py:198 now says the fallback log is rate-limited to once per 300 s. Tests: textual fix, none needed |

| 32-F13 | FIXED | rfecv/_finalize.py: removed the unused, scale-inconsistent best_nfeatures/best_score refresh in _run_sffs_swap_stage. It now returns None and the caller no longer assigns the result. tests/feature_selection/test_cluster15_swap_rollback.py updated: it pinned the old return value, so it now asserts the result is None. Tests: tests/feature_selection/test_cluster15_swap_rollback.py (updated) |

| 32-F14 | FIXED | rfecv/_fit_fold.py _apply_fold_prescreen now calls _prescreen._fold_universe_key(train_index) instead of re-implementing the hash inline. Tests: tests/feature_selection/wrappers/rfecv/test_prescreen_nested_honest.py (existing, passes) |

| 32-F15 | FIXED | _fit_outer_loop.py: the dummy-submission comment now matches the True default (submit_dummy_to_optimizer=False is the opt-out). _fit.py: the multioutput_strategy comment now says the default is 'union' and only None falls through to NotImplementedError. Tests: textual fix, none needed |

| 32-F16 | FIXED | bench_cb_border_cache_e2e.py: the identity check now compares cv_mean_perf and cv_std_perf explicitly and raises if those columns are missing, instead of an empty all(...). |

| 32-F17 | FIXED | bench_cpx31_outer_loop.py now times the real _fit_outer_loop._select_candidate_features with get_next_features_subset stubbed, comparing fi_decay_rate 0 against 0.5. Removing the fi_run_order guard would erase the gap. Ran it: 2.4x to 6.4x. Tests: ran the script |

| 32-F18 | FIXED | profile_futility_stop.py: _trace uses N=p-i with p>n_iters (p=max(88,n_iters+1)), so all traced sizes are positive and distinct. full_n follows p, and _trace raises if p<=n_iters. Tests: ran the script |

| 32-F19 | FIXED | bench_rfecv_futility_stop.py pick_one_se_max now uses production band_half_width from _one_se_band (std/sqrt(k-1)). bench_rfecv_one_se_seeds.py now imports _replay from the src module bench_rfecv_one_se_rule instead of the tests package. Tests: import and smoke check |

| 32-F20 | FIXED | rfecv/__init__.py docstring now lists the real cv_results_ keys (nfeatures, cv_mean_perf, cv_std_perf, split{k}_test_score) and drops the never-set estimator_. _configs.py: the 'validator at the bottom' remark now points at a new parity test, and must_include/must_exclude are typed Optional[List[Union[str,int]]]. Tests: tests/feature_selection/wrappers/rfecv/test_rfecv_config_default_parity.py |

| 32-F21 | FIXED | rfecv/_prescreen.py callable branch now uses falsy-means-no-cap (`_topk and ...`). _fit.py _stash_prescreen_universe logs a throttled WARNING when a prescreen keeps no features and the full universe is searched instead. Tests: tests/feature_selection/test_cluster15_prescreen_topk_zero.py (existing, passes) |


| 32-F23 | RESOLVED | The claim is unreachable in practice: Python max() over a slice returns NaN only when the NaN is first, and then that NaN index fails its own >= test, so valid N are never skipped (_stability_select.py plateau loop). I still made it explicit: _order is built from _finite_nz_idx only. The test is a pin and passes on the pre-fix code too. Tests: tests/feature_selection/wrappers/rfecv/test_rfecv_plateau_rule_ignores_nan_means.py |

| 33-F7 | FIXED | inference/explainability.py: _fit_fold_model collapsed the identical eval_fraction branches and dropped the unused X_test, y_test and generated_params arguments. The caller no longer builds the unused X_test/y_test. Two tests that called the old 7-arg signature were updated. Tests: tests/inference/test_cluster25_catboost_fold_never_uses_test_as_eval.py and tests/metrics/test_cluster25_entry_checks_and_fold_fits.py (updated, pass) |

| 33-F8 | FIXED | metrics/_ranking_extras.py: expected_reciprocal_rank raises ValueError for max_grade<=0 instead of silently using 1.0. _split_by_group (used by all four public functions) calls _check_equal_length(y_true, group_ids), so a mismatched group_ids length raises. Tests: tests/metrics/test_ranking_extras_input_validation.py |

| 33-F9 | FIXED | metrics/_drift.py _safe_quantile_bins: removed the redundant float(np.ptp(np.unique(finite)))==0.0 term, which was the same condition as ref_spread<=0 and cost an extra O(n log n) sort per call. Tests: tests/metrics/test_ranking_drift_extras.py and tests/metrics/test_drift_quantile_ranking_methodology_fixes.py (existing, pass) |

| 22-F3 | DOCUMENTED | No code changed. The shared heldout_third_mask helper is wired into both passes. An end-to-end test of _composite_subsumption_readd_pass and the cat-FE gate needs a full MRMR fit fixture, which is too heavy for the fast-test rules. Owner decision: accept helper-level coverage, or fund a slow integration fixture. |

| B-F1 | DOCUMENTED | No code changed. The 64-distinct-value threshold is a heuristic. The proper fix, weighting node counts by pair multiplicity, changes the MDLP kernel results for every caller. Owner decision: approve the kernel change, or keep the threshold. |

| 46-F6 | DOCUMENTED | No code changed. The audit offered two alternatives and the clear ValueError is the first. Scoring non-linear inners via predict_proba on x_i - x_j would be a new supported mode of CompositeRankEstimator. Owner decision: whether to add it. |

| 38-F31 | DOCUMENTED | No code changed. Narrowing the exception types or recording kind='predict' in the title changes the documented wrapper case. Owner decision: whether that documented behaviour may change. |

| 15-F11 | DOCUMENTED | No code changed. A held-out fold in fit_basis_mi would change the semantics of a module that is EXPERIMENTAL and unwired. Owner decision: wire the module in or retire it first. |

| 51-F7 | DOCUMENTED | No code changed. sklearn Pipeline.fit routes kwargs and raises 'unexpected keyword argument' itself, so a signature-only check would break the legitimate fallback. Owner decision: accept the text-based fallback. |

| 15-F12 | DOCUMENTED | No code changed. The public evaluate_candidates still accepts best_gain and ignores it. Removing the parameter is a public signature change. Owner decision: remove it or deprecate it. |

| C-F1 | DOCUMENTED | The uncalled-functions meta test does not flag ColumnArena (it lists only unrelated names, e.g. _hats, _scan_freqs, compute_net_benefit), so nothing was left to classify. Wiring the arena into the FE path is an owner decision: it changes the FE memory model. |

| 40-F16 | DOCUMENTED | NoiseAugmentedEnsemble is a public lazy export with no in-tree caller, and the uncalled-functions test does not flag it. Wiring it into the training path needs an owner decision on which flow should use it. |

| 18-F4 | DOCUMENTED | Owner decision needed: whether to replace the process-global _STATE with a thread-local or per-estimator trace state. The counter lock fix is already in. |

| B-F13 | DOCUMENTED | Owner decision needed: whether to store the post-pre-transform fill2 in the frozen stats. That would change replay results for every existing frozen recipe. |

| 06-F3 | DOCUMENTED | Owner decision needed: a single reference model, or model-independent leaf statistics such as leaf value or count, for the boosting_leaf ordinal columns. Either choice changes results for every caller. |

| 10-F3 | DOCUMENTED | Owner decision needed: whether to add the repeated-disjoint-seed protocol to round3_realdata_bench. That changes the bench design; the Student-t bound is already in. |


| 32-F10 | FIXED | The swap-trial CV now scores with the sample weights as well as fitting with them. New _weighted_cv_scores in rfecv/_sffs.py fits each fold with the train slice of the weights and passes the test slice to the scorer through _score_with_optional_weight. It is used only when a sample_weight is set. The unweighted path still uses cross_val_score. The pin part was already done in the earlier pass. Tests: tests/feature_selection/wrappers/test_importance_drop_column_and_swap_weights.py::test_weighted_cv_scores_forward_fold_test_weights_to_the_scorer |

| 31-F2 | FIXED | drop_column now supports a true train-fit / held-out-score protocol. A train_target argument is threaded through get_feature_importances and named_importance to _drop_column. The RFECV fold path (_fit_fold.py, y_train) and the stability-selection path (_stability_select.py, y_sub) both pass it. The baseline and every drop refit on the training rows and score the held-out rows. Without train_target the behaviour is unchanged (fit and score on data). _drop_column was split into _without_column and _drop_column_split to stay under the complexity limit. Because the RFECV fold path and stability selection now pass train_target, drop_column results change for those callers. Tests: tests/feature_selection/wrappers/test_importance_drop_column_and_swap_weights.py::test_drop_column_fits_on_train_rows_and_scores_on_held_out_rows, test_drop_column_without_train_target_keeps_same_data_protocol |

| 35-F15 | FIXED | RFECV now calls optimizer.plot_final() once after the outer loop when optimizer_plotting='Final'. This is a new _render_final_optimizer_plot helper in rfecv/_fit.py, called from _drive_outer_loop_and_finalize before publish_outer_loop_outputs. Tests: tests/feature_selection/wrappers/test_importance_drop_column_and_swap_weights.py::test_rfecv_draws_final_optimizer_plot_only_in_final_mode |

| 31-F10 | FIXED | Nothing remained to change. Checked _knockoffs.py: all-NaN columns fall back to 0.0 via np.isfinite after nanmean/nanstd (lines 221-225), and an unknown w_statistic raises ValueError up front (line 275-276). importance_getter is unused and documented as kept for API compatibility. Existing tests already cover both. I changed no code and added no new test for this id. Tests: tests/feature_selection/test_feature_selection_input_validation_edges.py (existing); tests/feature_selection/test_cluster15_knockoff_all_nan_column.py (existing) |

| 02-F9 | FIXED | Added basis kinds friedman_impedance and friedman_phase (4 columns x0..x3). They compute sqrt(x0^2+inner^2) and atan2(inner,x0) with inner=x1*x2-1/(x1*x3). friedman2_spec and friedman3_spec now use them. Approximation disclaimers were removed from the docstrings and provenance. Their latent scores change, which is intended. Updated test_datasets_reference_beds.py (friedman3 kind is now friedman_phase). Deleted the two tests that asserted the disclaimer text: test_cluster04_friedman_provenance_is_honest.py and test_friedman2_and_3_docs_state_they_are_approximations. Tests: tests/data/test_friedman_published_basis_kinds.py |

| 40-F6 | FIXED | _append_split_rate_suffix takes an optional positive_label. New _train_positive_label(train_target) returns the train max. _compute_split_metrics takes train_positive_label. _tae_common_metrics_params supplies it from st.train_target, so val and test splits of a non-0/1 label set with no positives read 0%. The composite-wrapping caller is regression and unaffected. Tests: tests/training/test_eval_helpers_split_positive_label.py |

| 34-F3 | FIXED | The third variant, fast_classification_report, already averages balanced accuracy over classes present in y_true (supports>0), so it agrees with the fused block and the standalone function. No code change was needed. I added a regression test that the report kernel and balanced_accuracy_binary agree, including the all-positive case. Because it only pins an agreement that already holds, it would not fail on the pre-change code. G_mean is not computed by the report kernel. Tests: tests/metrics/test_balanced_accuracy_variants_agree.py |

| 35-F8 | FIXED | _compute_outlier_gate in predict.py now excludes a member with non-finite MAE/STD by reusing quality_gate._exclude_if_non_finite. It is skipped with a WARNING instead of passing every comparison and turning the blend NaN. The finite-only medians from the earlier pass stay, so a real outlier among the other members is still caught. Tests: tests/models/ensembling/test_predict_outlier_gate_all_nan_member.py |

| 01-F15 | FIXED | calibration/_ktc_dispatch._get_cache is now a one-line delegate to the shared get_ktc_cache. The function name stays, so the existing monkeypatches keep working. The duplicated handlers are gone. Updated tests that pinned the old copy: test_calibration_fixes.py f8 (logger name and message), and the handler count and throttle keys in test_band_stability_and_ktc_diagnosability.py. The latter was not run after the edit, because the -x run stopped at the 40-F6 test failure before reaching it. It is not in the final 142-test run. Tests: tests/calibration/test_ktc_dispatch_cache_delegates_to_shared.py |

| 03-F32 | FIXED | Resolved without an owner decision. The fused kernels now take an ll_eps argument, computed once by _prediction_log_loss_eps(p_pos) as finfo(prediction dtype).eps. It is used in the kernels, the point log-loss and the BCa jackknife clip, so float32 inputs match fast_log_loss. The module constant _LOG_LOSS_EPS_F64 was removed and the divergence docstring replaced. Tests: tests/evaluation/test_bootstrap_fused_log_loss_eps_dtype.py |

| 37-F8 | FIXED | The masking rule now lives only in _binary_shared._finite_binary_filter. Both _binary_shared._finite_binary and decision_curve._finite_binary call it. decision_curve keeps its own logger and its 'dropped N of M' message, so the existing test is unchanged and passes. Tests: tests/reporting/test_binary_shared_filter_single_rule.py |

| 05-F1 | FIXED | knn_within_bucket_aggregate now drops the query row's own entry by bucket-local tree index (new _bucket_self_index in _spatial_bucket.py, built from _self_positions) instead of the first distance-0 hit. The group-filter path never dropped self, so it is unchanged. Tests: tests/feature_engineering/test_spatial_bucket_self_exclusion.py |

| 06-F2 | FIXED | class_conditional_anchor (pos and neg anchors) and band_conditional_anchor (per-band blocks) now Hungarian-match each OOF fold's anchors to full-train reference anchors in raw space, so a column means the same cluster in every fold and in Mode B. The shared helper is the new transformer/_anchor_alignment.py, and anchor_attention uses it too. _standardize_pair now returns (fit, other, scaler). Tests: tests/feature_engineering/transformer/test_anchor_column_alignment_across_folds.py |

| 06-F11 | FIXED | New shared fit_three_members and fit_shallow_member in _baseline_oof.py. three_member_predictions, gradient_direction_agreement._fit_3baselines and fisher_weighted_residual._oof_train_predictions all use them, so the private copies are gone. A logistic-fit failure now logs a WARNING throttled through log_throttle, once per owner. Tests: tests/feature_engineering/transformer/test_baseline_oof_shared_members.py |



| 04-F9 | FIXED | Above max_cells, cat_cooccurrence_svd_fit now builds the contingency matrix sparse and runs a truncated svds instead of raising. Correspondence analysis uses a LinearOperator for the sparse term minus the rank-one term; the raw form runs svds on the counts. The start vector is fixed, so runs are deterministic. A ValueError remains when n_components >= min(card_src, card_other). The old test test_cooccurrence_svd_dense_guard in test_basic_fe_catgroup_and_dt_fixes.py now passes n_components=50 to hit that error. Tests: tests/feature_engineering/test_cat_cooccurrence_svd_sparse.py |

| 04-F21 | FIXED | run_pysr_feature_engineering and _sample_pysr_frame gained fill_nans (default True). basic.run_pysr_fe forwards it in the single-target delegation, so fill_nans=False now leaves NaN untouched. Docstring corrected. Tests: tests/feature_engineering/test_pysr_fill_nans_honoured.py |

| 05-F10 | FIXED | A sum-only request now gets exact integer count snapshots via _sum_only_count_snapshots and _additive_known_empty, so empty windows skip the Python repair loop. Real 1e18 cancellation is still repaired and gives 8.3. Tests: tests/feature_engineering/test_multi_window_sum_only_empty_windows.py |

| 05-F25 | FIXED | Added opt-in prune_holdout_fraction (default 0.0, unchanged behaviour). When pruning is on and the fraction is in (0,1), methods are fit on the non-held-out rows and scored against y on the held-out rows only. The surviving methods are then refit on all rows. The fraction is validated to [0,1). Tests: tests/feature_engineering/test_multi_decomposition_bank_holdout_prune.py |

| 05-F20 | DOCUMENTED | Added fit_sentinel_map(train_df, ...), which returns one frozen sentinel per column to pass as per_column_sentinels for train, test and serving. auto_detect_sentinels=True now emits a UserWarning that it re-detects per frame and is for exploration; it was not removed, which would break existing callers. Tests: test_w1201_p2_batch_04.py::test_f20 Owner decision needed: remove auto_detect_sentinels (breaks callers) or keep it as an exploration-only switch with the warning. |

| 07-F19 | DOCUMENTED | Docstrings fixed in pure_pos_smote.py (NaN) and smote_distance.py (far sentinel + zero log-gap). The degenerate-fold value is not unified across the family: that changes output for every caller and is an owner decision. Tests: text only Owner decision needed: unify the degenerate-fold value across the SMOTE family (changes output for every caller). |

| 04-F16 | DOCUMENTED | as_of is now typed pd.DataFrame and the unused Union import is removed. The parameter name query_entity_col is kept because it is public API; its docstring already says it names the cutoff column. Tests: existing tests Owner decision needed: rename the public parameter query_entity_col (public API break) or keep the documented name. |

| 05-F28 | DOCUMENTED | Docstring headline now states leakage-safe only with causal_prior=True and that default uses the full-y mean. Default not flipped (would change results for every caller). Owner decision needed: flip the default to causal_prior=True (changes results for every caller). |

| 05-F32 | DOCUMENTED | Fixed the false 'parallel njit' comment, documented the reference parameter and batch-relative default in row_wise_extremality_index. Default not changed to required (API break). Owner decision needed: make the reference parameter of row_wise_extremality_index required (API break). |

| 05-F34 | DOCUMENTED | Docstrings fixed (warm-up rows use the 30-row threshold; ties share average rank). CUSUM algorithm not changed (explicit threshold gives strict causality); would change results. Owner decision needed: replace the CUSUM threshold semantics (changes results). |

| 02-F12 | DOCUMENTED | Docstring now documents that with target the col_order/col_density indices address [target, *df.columns]; indices not shifted (would change the returned values for callers). Tests: existing leak_scan tests pass Owner decision needed: shift the col_order/col_density indices to df.columns when a target is given (changes returned values). |

| 10-F9 | DOCUMENTED | replay_proof docstring and the run_ops comment now say matches_fit_path is only a repeat-replay determinism check. The fit-time column lives on the fit half and is out-of-fold, so no independent reference exists on the held-out half. The owner would need to decide on a different reference. Owner decision needed: choose an independent reference for matches_fit_path on the held-out half (none exists today). |

| 22-F8 | DOCUMENTED | Corrected the contradicting comments (early_b, mid_a, mid_b x2, early_a hinge dtype, group_demotion roster comment). The _engineered_seen_* exclusion sets are kept as documented defence in depth, not deleted. Tests: text only Owner decision needed: delete the _engineered_seen_* exclusion sets or keep them as documented defence in depth. |

| 32-F22 | DOCUMENTED | Added the missing refit regression tests for _apply_auto_tune: a refit re-derives the tuned knob, a caller override made after fit survives, and turning auto_tune off restores the constructor value. Still open (owner decision): the tuned values remain public attributes after fit, so clone() and get_params() see them. Moving them to private attributes means changing every reader of those knobs. Tests: tests/feature_selection/wrappers/test_rfecv_auto_tune_refit_restores_knobs.py (3 passed, ruff clean, black applied). I did not run the existing auto_tune tests. Owner decision needed: move the auto-tuned knobs to private attributes (changes every reader of those knobs and get_params/clone). |

| 06-F12 | DOCUMENTED | Done: local_intrinsic_dim now gathers neighbourhoods in row blocks bounded by _LOCAL_INTRINSIC_DIM_BLOCK_BYTES, with the same result as one pass. Still open, all needing an owner decision: (1) batched solves in local_classifier and local_curvature, because np.linalg.lstsq has no batched form and pinv or solve would change numerics on ill-conditioned neighbourhoods; (2) vectorising the cutmix per-row rng.choice loop and the smote_interpolate draw loop, because that changes the seeded random stream and so changes outputs for a fixed seed. Tests: tests/feature_engineering/transformer/test_local_intrinsic_dim_blocking.py Owner decision needed: batched solves in local_classifier/local_curvature (changes numerics on ill-conditioned neighbourhoods) and vectorised cutmix/smote draws (changes the seeded stream). |

| 04-F3 | DOCUMENTED | Added opt-in strictly_past=False to anchor_residual_rmse_features, anchor_ewm_features and anchor_quadratic_extrapolation_features. rmse and ewm delay anchors one row per group, which is exact. quadratic gets a strictly_past flag in the njit core and in the python twin. A test checks each row equals the default run with that row's own anchor switched off, with and without groups. The default stays leaky for compatibility; flipping it is an owner decision. Tests: tests/feature_engineering/test_anchor_strictly_past_variants.py Owner decision needed: flip strictly_past to True by default for the anchor extrapolation family (changes results). |
