# Audit 2026-11-30 - dispositions

| id | status | note |
|---|---|---|

| 10-F1 | FIXED | fit_B reused the name m for the shrinkage pseudo-count and the train MI. Renamed the score to `score` in run_ops.py. The claimed defect was verified in the code. Existing rows_B_*.jsonl files were not re-run or flagged. Tests: tests/feature_selection/test_w1130_fs_filters_and_benches.py::test_10_f1_fit_b_keeps_shrinkage_m |

| 10-F2 | FIXED | Added _kill_workers(executor) in _runner_pool.py. It terminates, joins and, if needed, kills every worker in executor._processes. _Slot.recycle and the failed-startup path in _spawn call it before shutdown, so a timed-out cell no longer keeps running next to its replacement. The false docstring was corrected. Tests: test_10_f2_kill_workers_terminates_running_task |

| 13-F1 | FIXED | In _probe_signals, np_ratio is now computed from the original n and p before the probe row cap. Only the RF probe uses the capped rows. Tests: test_13_f1_np_ratio_uses_original_rows |

| 14-F1 | FIXED | _stage_select_survivors now stores a plug-in copy of the II array (st.ii_arr_plugin) before the Miller-Madow re-rank. _stage_confirm_pairs passes that copy to the permutation confirmation, so the observation and the plug-in null are on the same scale. The MM and anti-redundancy values are still used for ranking and the floor. Tests: test_14_f1_confirmation_gets_plugin_ii (a stage-level test with patched helpers, not a full run of the cat-FE step) |

| 15-F1 | FIXED | The device branch of column_variances now treats the columns as a contiguous slice only when np.diff(idx)==1 holds, as the sibling _scan_device does. Otherwise it uses m[:, idx]. The test uses a fake cupy module, so it needs no GPU. Tests: test_15_f1_column_variances_device_permuted_order |

| 28-F1 | FIXED | _cheapest_pair and _merge_levels in _categorical_target_fold.py are now @njit(cache=True, nogil=True). The first-in-row-major tie order is unchanged. _agglomerate itself stays plain Python, but its O(k^3) inner loops now run compiled. I did not time a 500-level column. Tests: test_28_f1_agglomerate_helpers_are_jitted |

| B-F1 | PARTIAL | Reproduced the 0-cut result and fixed it. supervised_binning._mdlp_recurse now skips _dedupe_xy when x has 64 or fewer distinct values (_DISCRETE_X_MAX_DISTINCT). Tied or integer columns therefore keep their class proportions, and the test column now gets cuts. Continuous columns with duplicated rows are still deduplicated, so the adjacent-twin protection stays. What remains is the 64 threshold, which is a heuristic. Medium-cardinality tied columns above 64 distinct values still lose their within-tie class proportions. Weighting node counts by pair multiplicity would fix that but needs kernel changes. Tests: test_b_f1_mdlp_cuts_informative_tied_column |

| 02-F1 | FIXED | _exact_mi_independent now uses H(E[p/bin]) (entropy of bin-mean probability) instead of averaging per-row entropies, so noise columns get ~0 and drivers positive. The old pinning test test_exact_mi_averages_row_entropy.py was rewritten to expect 0 for the 0.1/0.9 and 0.5/0.5 example. Crosscheck now compares like with like for discrete columns. Tests: tests/evaluation/test_w1130_data_evaluation_batch.py::test_02_f1; tests/data/datasets/test_exact_mi_averages_row_entropy.py |

| 02-F2 | FIXED | generate_modelling_data now appends rep_<source name> to fnames for each repeated column, fixing the ValueError/IndexError for both shuffle modes. Tests: test_w1130_data_evaluation_batch.py::test_02_f2 |

| 03-F1 | FIXED | For 0/1 targets the per-group p-value is an exact binomial two-sided-extreme test (minority count vs overall rate) using the group sum added to the groupby agg; non-binary targets keep chi-square. Rare-binary noise column is no longer flagged. Bench case not added (audits/bench untouched). Tests: test_w1130_data_evaluation_batch.py::test_03_f1 |

| 03-F2 | FIXED | _ks_statistic_njit now advances both pointers over the whole tie group before comparing CDFs, matching scipy and the searchsorted path. Tests: test_w1130_data_evaluation_batch.py::test_03_f2 |

| 03-F3 | FIXED | leak_scan._spearman_against slices x_mat[rows, j:j+1] instead of x_mat[rows][:, [j]], avoiding a full-matrix copy per NaN column. Tests: test_w1130_data_evaluation_batch.py::test_03_f3 (equivalence check; the memory gain is not asserted) |

| 06-F1 | FIXED | boosted_attention: the per-layer prediction is now nan_to_num(mean over heads, nan=0), so rows that no fold validates (TimeSeriesSplit first block) get no residual update and the next layer's target stays finite. The output columns keep their NaN (NaN-preserving). Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |

| 06-F2 | PARTIAL | Fixed for anchor_attention only. Mode A now fits a reference KMeans on the full train (identical to the Mode B anchors, same seed/scaler). Each fold's anchors are Hungarian-matched to it in raw space and reordered before scoring, so sim_a{a} means the same cluster in every fold and in Mode B. Not done: class_conditional_anchor.py (sim_pos/sim_neg per anchor) and band_conditional_anchor.py (weights per anchor) have the same pattern. They need the same alignment applied; aggregates (soft, mass) are already stable. Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |

| 06-F3 | PARTIAL | One-hot encoding in boosting_leaf now builds its column set from the model config (every leaf id 0..min(2**max_depth,63)-1 for every tree), not from the data, so Mode A and Mode B frames have identical names and widths. Not done: the ordinal columns still hold per-fold leaf ids that mean different regions in each fold's model. Fixing that needs an owner decision (a single reference model, or model-independent leaf statistics such as leaf value or count), which changes results for every caller. Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |

| 07-F1 | FIXED | stacked_qnn._mode_a_nested allocated the output with np.empty, so rows that no outer fold validates held uninitialised memory. It now uses np.full(..., nan), matching stacked_attention. Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |

| 04-F1 | FIXED | Verified: pandas .dt field .astype(int dtype) raised on NaT. Added _cast_dt_field in basic.py: a field with any missing value becomes float64 with NaN (as polars keeps nulls); otherwise the requested int dtype is kept. Applied to the generic field path, week_of_year (nullable UInt32) and is_weekend (NaN where weekday is NaN). Cyclical pass reuses the NaN-safe field. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |

| 04-F2 | FIXED | Verified: plug-in MI never decreases under refinement, so noise was merged. discover_categorical_groups now requires, for label targets, the MI gain to exceed a chi-square null floor (new _null_mi_gain_threshold: 2n*gain ~ chi2 with extra_cells*(ky-1) dof, 1% level Bonferroni-split over the round's candidates) on top of min_mi_gain. Continuous (KSG) targets are unchanged. Genuine XOR interaction still merges; 5 noise columns stay singletons. Docstring updated. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |

| 05-F1 | PARTIAL | Verified. _drop_self_match now takes self_index (the query row's position in the finite-filtered tree) and drops the entry whose index equals it, falling back to the first distance-0 entry only if the row's own entry is absent from the ring. Added _self_positions mapping through the finite-ref mask; wired into knn_aggregate (via _self_excluded_neighbours), local_density_features, inverse_distance_weighted_aggregate, knn_label_dispersion_features and knn_gradient_features. Remaining: knn_within_bucket_aggregate still uses the distance-0 heuristic, since its per-bucket trees need a bucket-local self index. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |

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
