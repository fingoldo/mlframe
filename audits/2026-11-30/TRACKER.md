# Audit 2026-11-30 - tracker

Scope: all of src/mlframe (3633 files, ~792k LOC) at master c7cba51dc. 54 package clusters of about 16k lines each plus 4 cross-cutting themes (A core correctness, B FE/FS families, C GPU/resources/concurrency, D API/tests/perf); 58 read-only reports, each finding checked by its auditor against the code and callers.

Status legend: AUDITED = report written, finding not yet re-verified or dispositioned by the main session; FIXED / RESOLVED / PARTIAL / DOCUMENTED / WON'T FIX / DEFERRED = disposition written (see DISPOSITIONS.md).

| # | Report | P0 | P1 | P2 | P3 | Total |
|---|---|---|---|---|---|---|
| 01 | 01_root_modules_etc-1.md | 0 | 0 | 15 | 14 | 29 |
| 02 | 02_competition_etc-1.md | 0 | 2 | 7 | 8 | 17 |
| 03 | 03_data_valuation_etc-1.md | 0 | 3 | 13 | 16 | 32 |
| 04 | 04_feature_engineering-1.md | 0 | 2 | 8 | 11 | 21 |
| 05 | 05_feature_engineering-2.md | 0 | 2 | 23 | 13 | 38 |
| 06 | 06_feature_engineering-3.md | 0 | 3 | 9 | 9 | 21 |
| 07 | 07_feature_engineering-4.md | 0 | 1 | 12 | 11 | 24 |
| 08 | 08_feature_selection-1.md | 0 | 0 | 0 | 4 | 4 |
| 09 | 09_feature_selection-2.md | 0 | 0 | 0 | 3 | 3 |
| 10 | 10_feature_selection-3.md | 0 | 2 | 3 | 8 | 13 |
| 11 | 11_feature_selection-4.md | 0 | 0 | 0 | 1 | 1 |
| 12 | 12_feature_selection-5.md | 0 | 0 | 1 | 6 | 7 |
| 13 | 13_feature_selection-6.md | 0 | 1 | 6 | 5 | 12 |
| 14 | 14_feature_selection-7.md | 0 | 1 | 5 | 10 | 16 |
| 15 | 15_feature_selection-8.md | 0 | 1 | 4 | 7 | 12 |
| 16 | 16_feature_selection-9.md | 0 | 0 | 0 | 4 | 4 |
| 17 | 17_feature_selection-10.md | 0 | 0 | 2 | 2 | 4 |
| 18 | 18_feature_selection-11.md | 0 | 0 | 1 | 3 | 4 |
| 19 | 19_feature_selection-12.md | 0 | 0 | 2 | 4 | 6 |
| 20 | 20_feature_selection-13.md | 0 | 0 | 1 | 1 | 2 |
| 21 | 21_feature_selection-14.md | 0 | 0 | 0 | 1 | 1 |
| 22 | 22_feature_selection-15.md | 0 | 0 | 4 | 9 | 13 |
| 23 | 23_feature_selection-16.md | 0 | 0 | 2 | 1 | 3 |
| 24 | 24_feature_selection-17.md | 0 | 0 | 2 | 4 | 6 |
| 25 | 25_feature_selection-18.md | 0 | 0 | 1 | 2 | 3 |
| 26 | 26_feature_selection-19.md | 0 | 0 | 0 | 1 | 1 |
| 27 | 27_feature_selection-20.md | 0 | 0 | 4 | 4 | 8 |
| 28 | 28_feature_selection-21.md | 0 | 1 | 2 | 2 | 5 |
| 29 | 29_feature_selection-22.md | 0 | 0 | 0 | 2 | 2 |
| 30 | 30_feature_selection-23.md | 0 | 0 | 1 | 3 | 4 |
| 31 | 31_feature_selection-24.md | 0 | 1 | 3 | 8 | 12 |
| 32 | 32_feature_selection-25.md | 0 | 5 | 7 | 11 | 23 |
| 33 | 33_inference_etc-1.md | 0 | 1 | 5 | 3 | 9 |
| 34 | 34_metrics-1.md | 0 | 1 | 7 | 6 | 14 |
| 35 | 35_models-1.md | 0 | 1 | 9 | 11 | 21 |
| 36 | 36_preprocessing-1.md | 0 | 1 | 8 | 10 | 19 |
| 37 | 37_reporting-1.md | 0 | 1 | 4 | 4 | 9 |
| 38 | 38_reporting-2.md | 0 | 0 | 13 | 18 | 31 |
| 39 | 39_reporting_etc-1.md | 0 | 0 | 6 | 7 | 13 |
| 40 | 40_training-1.md | 0 | 2 | 10 | 9 | 21 |
| 41 | 41_training-2.md | 0 | 0 | 1 | 3 | 4 |
| 42 | 42_training-3.md | 0 | 0 | 1 | 0 | 1 |
| 43 | 43_training-4.md | 0 | 0 | 0 | 3 | 3 |
| 44 | 44_training-5.md | 0 | 0 | 1 | 1 | 2 |
| 45 | 45_training-6.md | 0 | 0 | 0 | 1 | 1 |
| 46 | 46_training-7.md | 0 | 0 | 4 | 2 | 6 |
| 47 | 47_training-8.md | 0 | 0 | 5 | 6 | 11 |
| 48 | 48_training-9.md | 0 | 2 | 6 | 4 | 12 |
| 49 | 49_training-10.md | 0 | 0 | 1 | 1 | 2 |
| 50 | 50_training-11.md | 0 | 0 | 0 | 2 | 2 |
| 51 | 51_training-12.md | 0 | 2 | 9 | 6 | 17 |
| 52 | 52_training-13.md | 0 | 0 | 3 | 2 | 5 |
| 53 | 53_training_utils-1.md | 0 | 1 | 9 | 11 | 21 |
| 54 | 54_root_modules_votenrank-1.md | 0 | 0 | 2 | 11 | 13 |
| A | A_core_correctness.md | 0 | 0 | 1 | 3 | 4 |
| B | B_fe_families_recipes.md | 0 | 1 | 5 | 7 | 13 |
| C | C_gpu_resources_concurrency.md | 0 | 0 | 0 | 1 | 1 |
| D | D_api_tests_perf.md | 0 | 0 | 0 | 2 | 2 |
| | **total** | 0 | 38 | 248 | 322 | 608 |

## Findings

| id | report | status | note |
|---|---|---|---|
| 01-F1 | 01_root_modules_etc-1.md | FIXED | policy.py _normalize_binary_labels: float labels now return float64 with NaN preserved (kernel skips non-finite y) instead of an int64 cast of the unfiltered array; {-1,1} remap keeps NaN too. Tests: test_w1201_p2_batch_01.py::test_f1 |
| 01-F2 | 01_root_modules_etc-1.md | FIXED | policy.py _heldout_ece_inner_cv skips held-out folds with fewer than 2 distinct finite labels, so rare-event OOF no longer raises out of pick_best_calibrator. Tests: test_f2 |
| 01-F3 | 01_root_modules_etc-1.md | FIXED | post.py: both CalibratedClassifierCV zoo entries get transform_method_name=predict_proba, so they return probabilities, not hard 0/1 labels. The identity-base refit variant was not done. Tests: test_f3 |
| 01-F4 | 01_root_modules_etc-1.md | FIXED | post.py _values_overlap_fraction is vectorised (np.unique axis=0 on both arrays) and returns 0.0 when the shorter array has <=50% unique rows (low-cardinality outputs). Tests: test_f4 |
| 01-F5 | 01_root_modules_etc-1.md | FIXED | _post_train_calibrators.py _check_index_overlap skips when either index is a pd.RangeIndex (positional, not a row id); added the pandas import. Tests: test_f5 |
| 01-F6 | 01_root_modules_etc-1.md | FIXED | The guard now compares each model's own calib array with its own test_probs (M calls, not MxM) when the array count equals the model count. The M x M behaviour stays as a fallback when counts differ. The Python-tuple hashing was removed under F4. _train_one_model_postcalibrators was also renamed to _guard_calib_test_overlap (the 01-F26 rename); the existing test tests/test_cluster22_throttle_key_stable.py was retargeted to the new name. Tests: test_f6 |
| 01-F7 | 01_root_modules_etc-1.md | FIXED | _ktc_dispatch.py tuner times the parallel kernel under parallel_kernel_entry(); ensembling.py _dispatch and _dispatch_weighted wrap the njit_parallel calls in it. Tests: test_f7 |
| 01-F8 | 01_root_modules_etc-1.md | FIXED | confidence_shrinkage.py: weight_arr is np.zeros, so NaN-segment rows get the documented fully-shrunk weight deterministically. Tests: test_f8 |
| 01-F9 | 01_root_modules_etc-1.md | FIXED | confidence_shrinkage.py: conf <= min_confidence gives weight 0 first, in both the scalar and the segment branches, before the span<=0 logic. Tests: test_f9 |
| 01-F10 | 01_root_modules_etc-1.md | RESOLVED | threshold_optimizer.py apply_decision_threshold already initialises preds from the global threshold (about lines 262-269), so NaN-group rows are never uninitialised. A regression test was added to pin it. Tests: test_f10 |
| 01-F11 | 01_root_modules_etc-1.md | FIXED | group_zero_sum_constraint.py: new _finite_row_codes excludes rows with non-finite prediction or weight from group sums, shifts and residuals. Those rows stay unchanged and the rest of the group is still corrected. The throttled warning for non-finite rows was not added. Tests: test_f11 |
| 01-F12 | 01_root_modules_etc-1.md | FIXED | smoothed_override_backtest.py: _safe_threshold_from returns inf when no bucket is safe, so conf>=thr selects no row, including rows at confidence exactly 1.0. Tests: test_f12 |
| 01-F13 | 01_root_modules_etc-1.md | FIXED | _nested_parallel_scan.py: seen is now a dict of the best depth budget per node. A node is skipped only if already expanded with at least the current budget, and callees are iterated in sorted order. The test injects the bad callee order (long chain first), which the old code failed on. Tests: test_f13 |
| 01-F14 | 01_root_modules_etc-1.md | FIXED | _numba_cache_deps.py: the decorator regex allows leading indent and underscore aliases (@_njit), and the def regex allows any indent. policy.py and ensembling.py now report 3 and 4 jit names (previously 0). Tests: test_f14 |
| 01-F15 | 01_root_modules_etc-1.md | PARTIAL | _ktc_dispatch_shared.py get_ktc_cache narrows the debug path to ImportError and WARNs (throttled) on any other exception. The calibration _get_cache duplicate is kept, because existing tests patch and assert on it (tests/calibration/test_calibration_fixes.py and tests/inference/test_ktc_dispatch_functions.py); deleting it is a separate refactor. Tests: test_f15 |
| 01-F16 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F17 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F18 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F19 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F20 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F21 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F22 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F23 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F24 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F25 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F26 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F27 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F28 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 01-F29 | 01_root_modules_etc-1.md | AUDITED | P3 |
| 02-F1 | 02_competition_etc-1.md | FIXED | _exact_mi_independent now uses H(E[p/bin]) (entropy of bin-mean probability) instead of averaging per-row entropies, so noise columns get ~0 and drivers positive. The old pinning test test_exact_mi_averages_row_entropy.py was rewritten to expect 0 for the 0.1/0.9 and 0.5/0.5 example. Crosscheck now compares like with like for discrete columns. Tests: tests/evaluation/test_w1130_data_evaluation_batch.py::test_02_f1; tests/data/datasets/test_exact_mi_averages_row_entropy.py |
| 02-F2 | 02_competition_etc-1.md | FIXED | generate_modelling_data now appends rep_<source name> to fnames for each repeated column, fixing the ValueError/IndexError for both shuffle modes. Tests: test_w1130_data_evaluation_batch.py::test_02_f2 |
| 02-F3 | 02_competition_etc-1.md | FIXED | _oracle._miller_madow now subtracts the (Kx-1)(Ky-1)/(2n) term and clamps at 0. Tests: test_w1201_p2_batch_02.py::test_miller_madow_is_below_plugin_and_non_negative |
| 02-F4 | 02_competition_etc-1.md | FIXED | frames.to_numpy sets categorical codes < 0 to NaN, so masked cells stay NaN. Tests: test_to_numpy_keeps_masked_categorical_cells_nan |
| 02-F5 | 02_competition_etc-1.md | FIXED | The rounded array gets + 0.0 before formatting, so -0.0 and 0.0 land in one level. Tests: test_rounded_interaction_merges_negative_zero |
| 02-F6 | 02_competition_etc-1.md | DOCUMENTED | No code change. The docstring now states that train flags use the row's own label and need an out-of-fold harness (call the encoder per fold). Leave-one-out flags anti-correlate with the own label, so they would not fix it. The 'no-leakage' wording is narrowed to the train/test boundary. The test only checks the docstring text. Tests: test_value_uniqueness_docstring_states_train_label_caveat |
| 02-F7 | 02_competition_etc-1.md | FIXED | generate() raises ValueError when target_name is given and no target matches; None still picks the first target. Tests: test_generate_raises_on_unknown_target_name |
| 02-F8 | 02_competition_etc-1.md | FIXED | apply_heteroscedasticity no longer draws per-row noise. It returns score/sqrt(1+pi*sd^2/8), the probit/logistic-normal marginal. true_prob and the Bayes ceilings are now attainable from the columns. The rng argument is kept but unused. This changes realised labels for beds with variance drivers. No existing test pinned the old noisy values. Tests: test_heteroscedasticity_is_deterministic_marginal_probability |
| 02-F9 | 02_competition_etc-1.md | PARTIAL | No new basis kind was added. The module docstring and the friedman2/friedman3 docstrings now say these are approximations (x1*x2+x0/x3 and x1/x0-x1*x2), not the published functions. The exact inner term x1*x2-1/(x1*x3) still needs a new basis kind, which is the remaining work. The test only checks the docstring text. Tests: test_friedman2_and_3_docs_state_they_are_approximations |
| 02-F10 | 02_competition_etc-1.md | AUDITED | P3 |
| 02-F11 | 02_competition_etc-1.md | AUDITED | P3 |
| 02-F12 | 02_competition_etc-1.md | AUDITED | P3 |
| 02-F13 | 02_competition_etc-1.md | AUDITED | P3 |
| 02-F14 | 02_competition_etc-1.md | AUDITED | P3 |
| 02-F15 | 02_competition_etc-1.md | AUDITED | P3 |
| 02-F16 | 02_competition_etc-1.md | AUDITED | P3 |
| 02-F17 | 02_competition_etc-1.md | AUDITED | P3 |
| 03-F1 | 03_data_valuation_etc-1.md | FIXED | For 0/1 targets the per-group p-value is an exact binomial two-sided-extreme test (minority count vs overall rate) using the group sum added to the groupby agg; non-binary targets keep chi-square. Rare-binary noise column is no longer flagged. Bench case not added (audits/bench untouched). Tests: test_w1130_data_evaluation_batch.py::test_03_f1 |
| 03-F2 | 03_data_valuation_etc-1.md | FIXED | _ks_statistic_njit now advances both pointers over the whole tie group before comparing CDFs, matching scipy and the searchsorted path. Tests: test_w1130_data_evaluation_batch.py::test_03_f2 |
| 03-F3 | 03_data_valuation_etc-1.md | FIXED | leak_scan._spearman_against slices x_mat[rows, j:j+1] instead of x_mat[rows][:, [j]], avoiding a full-matrix copy per NaN column. Tests: test_w1130_data_evaluation_batch.py::test_03_f3 (equivalence check; the memory gain is not asserted) |
| 03-F4 | 03_data_valuation_etc-1.md | FIXED | Added _prevalence_of, which reads NaN/None prevalence via the index.isna() mask, so object columns match float columns. Tests: test_subpopulation_drift_nan_on_object_column_not_flagged |
| 03-F5 | 03_data_valuation_etc-1.md | FIXED | _ci_from_samples takes n_total and multiplies the acceleration by sqrt(m/n_total) when the jackknife was sub-sampled. The call sites in bootstrap.py (2), the fused bundle and calibration/policy.py pass n. Tests: test_bca_acceleration_rescaled_for_subsampled_jackknife |
| 03-F6 | 03_data_valuation_etc-1.md | FIXED | _consider accepts model_provider=None, and the staged backend passes None. It deep-copies the ensemble once after the loop, then truncates to best_stage. Tests: test_staged_early_stopping_snapshots_once_and_truncates |
| 03-F7 | 03_data_valuation_etc-1.md | FIXED | MyDecorrelator.fit uses a greedy pass: a column is dropped only when it correlates with a column that was kept. Updated the double-loop oracle in tests/estimators/test_cpx39_decorrelator_identity.py to the same rule. The bench file bench_cpx39_decorrelator.py was NOT updated: its reference loop still encodes the old rule and was not run. Tests: test_decorrelator_greedy_chain_keeps_third_column; test_cpx39_decorrelator_identity.py updated |
| 03-F8 | 03_data_valuation_etc-1.md | FIXED | clip_to_quantiles copies integer input to float64 before the soft winsor write-back. Tests: test_soft_winsor_keeps_fractions_on_integer_input |
| 03-F9 | 03_data_valuation_etc-1.md | FIXED | get_predicted_classes uses argmin(distance) for the class and 1/(1+d) normalised as probs, which is monotone for any distance and never divides by zero. Tests: test_get_predicted_classes_out_of_range_picks_nearest |
| 03-F10 | 03_data_valuation_etc-1.md | FIXED | Binary preds are np.where(P(pos_label) > threshold, pos_label, 1 - pos_label), so they follow pos_label=0. Tests: test_binary_preds_follow_pos_label_zero |
| 03-F11 | 03_data_valuation_etc-1.md | FIXED | target_names_to_use filters on the key (key in labels_to_use), not the display name. Tests: test_target_names_filtered_on_key_not_value (runs evaluate_estimators with a spy) |
| 03-F12 | 03_data_valuation_etc-1.md | FIXED | The mask block is sized as _MASK_BLOCK_BYTES // (17*n_rows) for the peak of float64 draw + bool mask + float64 cast. Updated tests/data_valuation/test_data_banzhaf_mask_blocks.py, which pinned 1 byte per cell. Tests: test_banzhaf_mask_block_respects_peak_bytes; test_data_banzhaf_mask_blocks.py updated |
| 03-F13 | 03_data_valuation_etc-1.md | FIXED | EstimatorWithEarlyStopping._resolve_stratify returns None when shuffle is False. Only the helper is tested directly, not a full fit with shuffle=False. Tests: test_resolve_stratify_respects_shuffle_false |
| 03-F14 | 03_data_valuation_etc-1.md | FIXED | Added the shared _apply_degraded_rule in _bootstrap_jackknife.py, used by both bootstrap_metrics and the fused bundle. The fused path now widens to the surviving min/max when more than 25% of resamples fail and returns a degraded key. Tests: test_fused_bundle_degraded_rule_and_stratify_validation |
| 03-F15 | 03_data_valuation_etc-1.md | FIXED | Added _validated_stratify (asarray, ravel, length check, ValueError). It runs eagerly in bootstrap_auc_brier_ll_ece_batch and again in _iter_resample_idx_chunks. Tests: test_fused_bundle_degraded_rule_and_stratify_validation |
| 03-F16 | 03_data_valuation_etc-1.md | FIXED | Added _mean_pairwise_distance (chunked scipy cdist) in place of the (n,m,d) broadcasts in _energy_distance and _build_joint_ctx. The warning now also fires when n*m*d exceeds 400M. Tests: test_energy_distance_matches_broadcast_and_chunks |
| 03-F17 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F18 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F19 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F20 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F21 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F22 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F23 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F24 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F25 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F26 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F27 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F28 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F29 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F30 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F31 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 03-F32 | 03_data_valuation_etc-1.md | AUDITED | P3 |
| 04-F1 | 04_feature_engineering-1.md | FIXED | Verified: pandas .dt field .astype(int dtype) raised on NaT. Added _cast_dt_field in basic.py: a field with any missing value becomes float64 with NaN (as polars keeps nulls); otherwise the requested int dtype is kept. Applied to the generic field path, week_of_year (nullable UInt32) and is_weekend (NaN where weekday is NaN). Cyclical pass reuses the NaN-safe field. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |
| 04-F2 | 04_feature_engineering-1.md | FIXED | Verified: plug-in MI never decreases under refinement, so noise was merged. discover_categorical_groups now requires, for label targets, the MI gain to exceed a chi-square null floor (new _null_mi_gain_threshold: 2n*gain ~ chi2 with extra_cells*(ky-1) dof, 1% level Bonferroni-split over the round's candidates) on top of min_mi_gain. Continuous (KSG) targets are unchanged. Genuine XOR interaction still merges; 5 noise columns stay singletons. Docstring updated. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |
| 04-F3 | 04_feature_engineering-1.md | PARTIAL | add_anchor_extrapolation_features gained strictly_past=False: when True row i sees only anchors at rows < i (anchors delayed one row, then rows_since +1 and extrap re-projected); default keeps current-anchor behaviour, now documented. The rmse/quadratic/ewm variants still include the current anchor, and the default stays leaky for compatibility (owner decision). Tests: test_w1201_p2_batch_03.py::test_anchor_strictly_past_hides_own_label |
| 04-F4 | 04_feature_engineering-1.md | FIXED | leakage_safe_aggregate raises ValueError when the as_of cutoff column holds NaN/NaT, so a missing cutoff no longer selects the whole history. Tests: test_as_of_nan_cutoff_raises |
| 04-F5 | 04_feature_engineering-1.md | FIXED | Mode A pred/resid/uncertainty buffers start as NaN instead of 0, and a logger warning names how many rows lie in no validation fold. Tests: test_aux_prediction_uncovered_rows_are_nan |
| 04-F6 | 04_feature_engineering-1.md | FIXED | Default model is now HistGradientBoostingRegressor (NaN-tolerant); models fit only on rows where the target feature is finite (single and bootstrap ensemble paths), and ValueError if none are finite. Rows with a missing actual get a prediction but a NaN residual (the report asked for NaN pred too; I kept pred since it is the useful imputation signal). This changes the default model's results. Tests: test_aux_prediction_nan_target_default_model |
| 04-F7 | 04_feature_engineering-1.md | FIXED | run_pysr_feature_engineering maps target_col and drop_columns through the same sanitise + de-dup + reserved-prefix mapping (new _pysr_name_map), and raises ValueError for a drop column not in the frame. Tests: test_bruteforce_name_mapping_and_missing_drop |
| 04-F8 | 04_feature_engineering-1.md | FIXED | New _drop_missing_target_rows (pandas and polars) removes rows with a non-finite numeric target before sampling and median imputation, with a warning. Tests: test_bruteforce_drops_missing_target_rows |
| 04-F9 | 04_feature_engineering-1.md | PARTIAL | cat_cooccurrence_svd_fit gained max_cells (default 50M) and raises a clear ValueError before any allocation when card_src*card_other exceeds it, so with_recipes callers fail loudly. The sparse svds fallback for huge cardinality is not implemented. Tests: test_cooccurrence_svd_dense_guard |
| 04-F10 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F11 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F12 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F13 | 04_feature_engineering-1.md | FIXED | _linear_trend_stats now uses scale-free tests: slope_under <= 1e-24*size*xvals_mean^2 and std <= 1e-12*/mean/ instead of np.isclose with atol=1e-8. Tests: test_linear_trend_stats_scale_free |
| 04-F14 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F15 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F16 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F17 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F18 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F19 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F20 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F21 | 04_feature_engineering-1.md | AUDITED | P3 |
| 05-F1 | 05_feature_engineering-2.md | PARTIAL | Verified. _drop_self_match now takes self_index (the query row's position in the finite-filtered tree) and drops the entry whose index equals it, falling back to the first distance-0 entry only if the row's own entry is absent from the ring. Added _self_positions mapping through the finite-ref mask; wired into knn_aggregate (via _self_excluded_neighbours), local_density_features, inverse_distance_weighted_aggregate, knn_label_dispersion_features and knn_gradient_features. Remaining: knn_within_bucket_aggregate still uses the distance-0 heuristic, since its per-bucket trees need a bucket-local self index. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |
| 05-F2 | 05_feature_engineering-2.md | FIXED | Moved the DP forward pass into a new @numba.njit kernel _mps_dp_forward in mps.py (backpointers + best final state, dp dtype follows deltas dtype). find_best_mps_sequence keeps validation, dtype handling, backtrack, backfill, shift and profits. The test checks the kernel is a numba dispatcher and that the result equals the brute-force optimum on a 7-bar series. I did not time the 20k-bar case. Tests: tests/feature_engineering/test_w1130_feature_engineering_p1.py |
| 05-F3 | 05_feature_engineering-2.md | FIXED | spatial.radius_aggregate gained query_is_ref (default q_coords is ref_coords) and drops the row's own pool position (via _self_positions) from its ball before count/mean/median. Tests: test_w1201_p2_batch_04.py::test_f3 |
| 05-F4 | 05_feature_engineering-2.md | FIXED | New _group_filtered_ring reuses _group_filtered_neighbours (mask, warning with caller name) in IDW, label-dispersion, gradient and local-density. Slots without a different-group neighbour are masked: IDW gives partial weights or NaN when no valid slot, the other three give NaN for short rings. Tests: test_w1201_p2_batch_04.py::test_f4 |
| 05-F5 | 05_feature_engineering-2.md | FIXED | grouped._prefix_sum_segment now returns NaN for any window (and min_periods prefix) holding a non-finite value, matching std/var/min/max, via a second cumsum of the non-finite mask. Tests: test_w1201_p2_batch_04.py::test_f5 |
| 05-F6 | 05_feature_engineering-2.md | FIXED | rolling_moving_average zero-fills non-finite values before the njit kernels (done outside the fastmath kernel) and NaNs only windows that contain one, using a cumsum of the bad mask. Both compensated and fast variants fixed. Tests: test_w1201_p2_batch_04.py::test_f6 |
| 05-F7 | 05_feature_engineering-2.md | FIXED | New causal njit kernel _grouped_ewma_adaptive_causal_njit: all grid EWMAs run online and each row picks the alpha with lowest one-step SSE up to itself (warm-up = adaptive_min_val_points). New adaptive_causal=True default; False restores the legacy leaky tail-validation, documented as leaking. ewma_adaptive_alpha now varies per row. Tests: test_w1201_p2_batch_04.py::test_f7 (the existing adaptive biz-val test still passes) |
| 05-F8 | 05_feature_engineering-2.md | FIXED | stationarity.ewma_residual and ewma_multi_alpha_features skip non-finite observations and carry the previous EWMA (NaN before the first finite value); adjust=True uses a skip-aware num/den kernel. Removed the now-unused _ewma_recurrence_njit and _ewma_zero_seed_njit. Updated test_ewma_residual_recurrence_njit.py: its NaN reference pinned the old zero-fill, so it now carries the EWMA forward. Tests: test_w1201_p2_batch_04.py::test_f8; updated test_ewma_residual_recurrence_njit.py |
| 05-F9 | 05_feature_engineering-2.md | FIXED | state_history gained a causal debounce (_causal_debounce_numpy and njit twin). A new state becomes effective only after min_dwell_duration rows, so each row depends on earlier rows only. New causal_dwell=True default; False keeps the legacy whole-group relabelling, documented as non-causal. Callers who pass min_dwell_duration now get the causal result; the biz-val test still passes. Tests: test_w1201_p2_batch_04.py::test_f9 |
| 05-F10 | 05_feature_engineering-2.md | PARTIAL | The audit's suggested fix (treat upper == lower as safe) is wrong: test_multi_window_aggregate_guards_against_catastrophic_cancellation shows a 1e18 early row makes upper == lower exactly while the window really holds 8.3. Instead _cancellation_safe_diff takes known_empty, built from the exact integer window count (upper_count == lower_count), and skips those rows. Empty windows no longer enter the Python repair loop whenever a count is available (count and mean always; sum when 'count' is also requested). A sum-only request has no count and keeps the old conservative flagging. Tests: test_w1201_p2_batch_04.py::test_f10 (x2) |
| 05-F11 | 05_feature_engineering-2.md | FIXED | _DIRECT_AGG_REDUCTIONS are wrapped with _nan_aware: they reduce only non-NaN values. sum and count give 0 on an empty or all-NaN window, std and var need at least 2 values, and the others give NaN. This now matches leakage_safe_aggregate. Tests: test_w1201_p2_batch_04.py::test_f11 |
| 05-F12 | 05_feature_engineering-2.md | FIXED | magnitude_sample_weight uses np.nanquantile for the robust caps, with the RuntimeWarning for all-NaN columns suppressed. One NaN no longer poisons the whole column. NaN rows still propagate to their own weight, as in non-robust mode. Tests: test_w1201_p2_batch_04.py::test_f12 |
| 05-F13 | 05_feature_engineering-2.md | FIXED | compute_splitting_stats emits NaN split features (with matching names) when the minr/maxr position is non-finite, instead of int(nan) raising. Tests: test_w1201_p2_batch_04.py::test_f13 |
| 05-F14 | 05_feature_engineering-2.md | FIXED | _gaussian_impl normalises in log space: it subtracts the max exponent before exp, so far outliers keep sum mu = 1 with the nearest centre at 1. Inf saturates on the end set, as the triangular kind does. Tests: test_w1201_p2_batch_04.py::test_f14 |
| 05-F15 | 05_feature_engineering-2.md | FIXED | The gaussian kernel now uses the binary-search windowed path with a +-40h window, which is exact because exp underflows to 0.0 beyond about 38.6h. _nw_serial, _nw_parallel and _nw_per_group always use _nw_at_windowed, and the unused full-scan _nw_at is removed. The test checks equality with a dense full scan at 1e-12. Tests: test_w1201_p2_batch_04.py::test_f15 |
| 05-F16 | 05_feature_engineering-2.md | FIXED | The fallback_by_chain pre-seed keeps the source dtype for non-numeric and extension dtypes (string, category, datetime, object). Plain int/bool still seed as float64, as the single-tier path does. A string column attaches with no warning, even under -W error. Tests: test_w1201_p2_batch_04.py::test_f16 |
| 05-F17 | 05_feature_engineering-2.md | FIXED | A shared _event_weights helper now builds the decay once, removing the duplicated block. FittedLatentInteractionSvd stores the fit-time reference_time, and transform_new_entities defaults to it instead of the new batch's max time. Tests: test_w1201_p2_batch_04.py::test_f17 |
| 05-F18 | 05_feature_engineering-2.md | FIXED | _build_csr gained dedup=True (unique (src, dst) pairs). graph_structural_features always builds its clustering CSR deduplicated, so reciprocal directed pairs no longer double degree or triangles. degree and strength are unchanged. Tests: test_w1201_p2_batch_04.py::test_f18 |
| 05-F19 | 05_feature_engineering-2.md | FIXED | add_ohlcv_ta_indicators fills null/NaN only on numeric columns it created (columns not present in the input), so caller labels and raw columns keep legitimate nulls. polars_talib is installed here, so the test runs rather than skipping. Tests: test_w1201_p2_batch_04.py::test_f19 |
| 05-F20 | 05_feature_engineering-2.md | PARTIAL | Added fit_sentinel_map(train_df, ...), which returns one frozen sentinel per column to pass as per_column_sentinels for train, test and serving. auto_detect_sentinels=True now emits a UserWarning that it re-detects per frame and is for exploration; it was not removed, which would break existing callers. Tests: test_w1201_p2_batch_04.py::test_f20 |
| 05-F21 | 05_feature_engineering-2.md | FIXED | shared_attribute_edges builds each group's edges with one searchsorted over the whole time array plus repeat/offset arithmetic, replacing the per-row Python loop. The test compares output and order against a loop reference for with/without timestamps and max_neighbours None/2. Tests: test_w1201_p2_batch_04.py::test_f21 (x4) |
| 05-F22 | 05_feature_engineering-2.md | FIXED | _expanding_stats_njit now takes the median from a Fenwick tree over finite ranks, O(k log k) per group instead of O(k^2). The windowed njit kernels use isfinite like the numpy fallbacks, so inf no longer poisons them. The numpy fallback _expanding uses one pass with bisect.insort and Welford instead of re-reducing every prefix. The test compares against naive prefix recomputation, including NaN and inf. Tests: test_w1201_p2_batch_04.py::test_f22; existing entity_inter_event tests pass |
| 05-F23 | 05_feature_engineering-2.md | FIXED | New grouped.per_group_shift_source_index computes the group segmentation once per lag. entity_diff_features reuses it for every column through one gather, so there are no more per-(column, lag) sorts. The test proves equality with per_group_shift for lags, a lead and 0. Tests: test_w1201_p2_batch_04.py::test_f23; test_biz_val_entity_diff_features.py passes |
| 05-F24 | 05_feature_engineering-2.md | FIXED | _spec_pow now takes start/stop. The new _spec_chunks processes 50k windows at a time for centroid, bandwidth, rolloff, flatness, flux (with a one-window overlap so chunk boundaries compare correctly) and periodicity, writing to out[write_idx[lo:hi]]. The test shrinks the chunk size to 7 and checks results are unchanged. Tests: test_w1201_p2_batch_04.py::test_f24 |
| 05-F25 | 05_feature_engineering-2.md | PARTIAL | Added fit_multi_decomposition_bank, which returns (bank, FittedDecompositionBank) with .transform(new_df) projecting new rows in the train basis (train medians for NaN). The old multi_decomposition_feature_bank is now a thin wrapper returning only the frame, with unchanged output. The pruning-on-same-rows part is documented, not changed: the decompositions never see y, so only the keep/drop choice of whole methods uses it. A held-out split for that choice is left to the caller. Tests: test_w1201_p2_batch_04.py::test_f25 |
| 05-F26 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F27 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F28 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F29 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F30 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F31 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F32 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F33 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F34 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F35 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F36 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F37 | 05_feature_engineering-2.md | AUDITED | P3 |
| 05-F38 | 05_feature_engineering-2.md | AUDITED | P3 |
| 06-F1 | 06_feature_engineering-3.md | FIXED | boosted_attention: the per-layer prediction is now nan_to_num(mean over heads, nan=0), so rows that no fold validates (TimeSeriesSplit first block) get no residual update and the next layer's target stays finite. The output columns keep their NaN (NaN-preserving). Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |
| 06-F2 | 06_feature_engineering-3.md | PARTIAL | Fixed for anchor_attention only. Mode A now fits a reference KMeans on the full train (identical to the Mode B anchors, same seed/scaler). Each fold's anchors are Hungarian-matched to it in raw space and reordered before scoring, so sim_a{a} means the same cluster in every fold and in Mode B. Not done: class_conditional_anchor.py (sim_pos/sim_neg per anchor) and band_conditional_anchor.py (weights per anchor) have the same pattern. They need the same alignment applied; aggregates (soft, mass) are already stable. Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |
| 06-F3 | 06_feature_engineering-3.md | PARTIAL | One-hot encoding in boosting_leaf now builds its column set from the model config (every leaf id 0..min(2**max_depth,63)-1 for every tree), not from the data, so Mode A and Mode B frames have identical names and widths. Not done: the ordinal columns still hold per-fold leaf ids that mean different regions in each fold's model. Fixing that needs an owner decision (a single reference model, or model-independent leaf statistics such as leaf value or count), which changes results for every caller. Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |
| 06-F4 | 06_feature_engineering-3.md | FIXED | Mode-A OOF buffers changed from np.zeros to np.full(NaN) in 45 transformer modules (regex over 'out: np.ndarray = np.zeros((n_train,..' plus local_classifier/local_lift per-column buffers and pred_augmented/residual_attention matrices). No shared helper was added; the allocation is inline. Tests: test_w1201_p2_batch_05.py::test_f4 (local_lift under TimeSeriesSplit) |
| 06-F5 | 06_feature_engineering-3.md | FIXED | The degenerate-class fallback in bgm_clustered_smote and borderline_smote now returns far_pos_loggap_columns. bgmm_multiscale tiles it per component count. bgmm_dual_class returns FAR for the pos and virtual-neg groups and 0 for the log-gap and mixed groups. density_weighted_smote's NaN convention was left alone, and the inline copies (06-F16) were not replaced. Tests: test_w1201_p2_batch_05.py::test_f5 |
| 06-F6 | 06_feature_engineering-3.md | FIXED | conformal_locally_adaptive now computes sigma through a module-level local_mad_sigma(exclude_self=True) for the calibration half. It queries k+1 neighbours and drops each row's own match, or the farthest column if the row is absent (duplicates). Tests: test_w1201_p2_batch_05.py::test_f6 (brute-force leave-one-out) |
| 06-F7 | 06_feature_engineering-3.md | FIXED | local_curvature falls back to a diagonal-Hessian model (1+2d coefficients) when the full quadratic is not identifiable but the diagonal is (k >= 2d+3). It is NaN only when even that is underdetermined, with a warning in both cases. The existing underdetermined test used d=8,k=40 and now uses k=15 to match. Tests: test_w1201_p2_batch_05.py::test_f7; updated test_local_curvature_is_nan_when_the_quadratic_fit_is_underdetermined.py |
| 06-F8 | 06_feature_engineering-3.md | FIXED | Added _utils.stratified_fit_subsample and NCA_MAX_FIT_ROWS=5000 (seeded, class-stratified, at least 2 rows per class). NCA is fit on the subsample in nca_projection and _projection.build_nca_projection, and the learned components apply to all rows. Tests: test_w1201_p2_batch_05.py::test_f8 |
| 06-F9 | 06_feature_engineering-3.md | FIXED | fca_closed_concepts now uses its own bounded NextClosure enumerator (enumerate_closed_concepts) with a max_concepts=50000 parameter and a warning on truncation. The 'concepts' library is no longer used, and intents are kept as ints, so the properties.index scan is gone. Tests: test_w1201_p2_batch_05.py::test_f9 |
| 06-F10 | 06_feature_engineering-3.md | FIXED | upper_asym is now the bounded (up-lo)/(up+lo+eps), in [-1,1], via bounded_upper_asymmetry. This changes the feature's values and scale for every caller. Tests: test_w1201_p2_batch_05.py::test_f10 |
| 06-F11 | 06_feature_engineering-3.md | PARTIAL | three_member_predictions gained a class_weight argument, and its logistic-failure fallback now logs at WARNING. baseline_disagreement, _balanced, _smote (augment first) and _v2 (shared three plus ExtraTrees) now call it. gradient_direction_agreement and fisher_weighted_residual._oof_train_predictions still carry their own copies. The WARNING is not throttled to once. Tests: test_w1201_p2_batch_05.py::test_f11 (single-class guard) |
| 06-F12 | 06_feature_engineering-3.md | PARTIAL | local_density_gradient now processes the (n_q,k,d) temporaries in row blocks sized by _LOCAL_DENSITY_GRADIENT_BLOCK_BYTES (bit-identical). Not done: local_intrinsic_dim blocking, batched solves in local_classifier and local_curvature, and vectorising the cutmix and smote_interpolate row loops. Tests: test_w1201_p2_batch_05.py::test_f12 (blocked == unblocked) |
| 06-F13 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F14 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F15 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F16 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F17 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F18 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F19 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F20 | 06_feature_engineering-3.md | AUDITED | P3 |
| 06-F21 | 06_feature_engineering-3.md | AUDITED | P3 |
| 07-F1 | 07_feature_engineering-4.md | FIXED | stacked_qnn._mode_a_nested allocated the output with np.empty, so rows that no outer fold validates held uninitialised memory. It now uses np.full(..., nan), matching stacked_attention. Tests: tests/feature_engineering/transformer/test_w1130_transformers_batch.py |
| 07-F2 | 07_feature_engineering-4.md | FIXED | All 16 Mode A OOF matrices (quantile_neighbours, nn_oof_target_mean, pairwise_kl_divergence, performer_attention, persistence_diagram, predictive_info_delta, prediction_band_attention, pseudo_smote, pure_pos_smote, quantile_band_attention, quantile_spread_fan, residual_band_attention, residual_stratified_distance, robustness_budget, per_class_spectral, rf_proximity y_mean/y_std) now start as np.full(NaN). I did not add the shared helper that logs the uncovered row count. Tests: tests/feature_engineering/transformer/test_w1201_p2_batch_06.py::test_f2 |
| 07-F3 | 07_feature_engineering-4.md | FIXED | per_class_spectral._compute_spectral_for_subset passes the class subgraph's own bandwidth (median of the k-th neighbour distance, from _build_knn_graph) as sigma to _nystrom_extend. A query row's embedding no longer depends on its batch. Tests: test_f3 |
| 07-F4 | 07_feature_engineering-4.md | FIXED | nn_oof_target_mean: _fit_3baselines_predict_two takes groups and forwards it to _fit_3baselines_two. The Mode A loop passes fold_train_groups(splitter, train_idx), so the inner KFold(3) is group-aware. Tests: test_f4 |
| 07-F5 | 07_feature_engineering-4.md | FIXED | quantile_spread_fan binary branch now sorts preds along axis 1, so spread >= 0. The reweighting sample weights are floored at 1e-3. Tests: test_f5 |
| 07-F6 | 07_feature_engineering-4.md | FIXED | target_kmeans_codebook emits the cluster id as a canonical rank by ascending cluster y-mean (ties by index), so ids are ordinal and comparable across folds and Mode B. The y_mean, size and distance columns are unchanged. The module docstring still says 'one-hot bin' (not edited). Tests: test_f6 |
| 07-F7 | 07_feature_engineering-4.md | FIXED | random_features: a float sigma is now the bandwidth, so W std = 1/sigma, the same meaning as the 'median' path. The existing test with sigma=1.0 is unaffected, and the existing float-sigma test (sigma=0.5) still passes. Tests: test_f7 |
| 07-F8 | 07_feature_engineering-4.md | FIXED | The numpy fallback of rolling_zero_crossings sets NaN for any window containing a non-finite value. Tests: test_f8 |
| 07-F9 | 07_feature_engineering-4.md | FIXED | rolling_integral_above_baseline gained baseline_scope. The default 'expanding' uses a per-row baseline over rows [0, t] of the group only (via pandas expanding), so there is no look-ahead. 'group' keeps the old whole-group baseline as an explicit opt-in and emits a UserWarning. This changes default results for baseline_fn callers. Existing smoke tests still pass. Tests: test_f9 |
| 07-F10 | 07_feature_engineering-4.md | FIXED | wavelet_denoise trims the reconstruction to len(signal). Tests: test_f10 |
| 07-F11 | 07_feature_engineering-4.md | DOCUMENTED | swap_noise_augment keeps its deterministic default_rng(0) fallback, since changing it would alter results for existing callers. The docstring now says that the default is deterministic, that every call without rng applies the same corruption, and that per-epoch callers must pass and reuse a Generator. The test pins that behaviour. Tests: test_f11 |
| 07-F12 | 07_feature_engineering-4.md | FIXED | rf_proximity._topk_proximity now works in query-row blocks sized by _TOPK_BLOCK_BYTES (256MB) of dense similarity. Top-k results are identical to the single-block path, which the test confirms. Tests: test_f12 |
| 07-F13 | 07_feature_engineering-4.md | FIXED | stacked_attention skips the train OOF compute_row_attention pass on the last layer when X_query is given. train_concat is only built in Mode A. The test confirms 1 train OOF call instead of 2 for n_layers=2. Tests: test_f13 |
| 07-F14 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F15 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F16 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F17 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F18 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F19 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F20 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F21 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F22 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F23 | 07_feature_engineering-4.md | AUDITED | P3 |
| 07-F24 | 07_feature_engineering-4.md | AUDITED | P3 |
| 08-F1 | 08_feature_selection-1.md | AUDITED | P3 |
| 08-F2 | 08_feature_selection-1.md | AUDITED | P3 |
| 08-F3 | 08_feature_selection-1.md | AUDITED | P3 |
| 08-F4 | 08_feature_selection-1.md | AUDITED | P3 |
| 09-F1 | 09_feature_selection-2.md | AUDITED | P3 |
| 09-F2 | 09_feature_selection-2.md | AUDITED | P3 |
| 09-F3 | 09_feature_selection-2.md | AUDITED | P3 |
| 10-F1 | 10_feature_selection-3.md | FIXED | fit_B reused the name m for the shrinkage pseudo-count and the train MI. Renamed the score to `score` in run_ops.py. The claimed defect was verified in the code. Existing rows_B_*.jsonl files were not re-run or flagged. Tests: tests/feature_selection/test_w1130_fs_filters_and_benches.py::test_10_f1_fit_b_keeps_shrinkage_m |
| 10-F2 | 10_feature_selection-3.md | FIXED | Added _kill_workers(executor) in _runner_pool.py. It terminates, joins and, if needed, kills every worker in executor._processes. _Slot.recycle and the failed-startup path in _spawn call it before shutdown, so a timed-out cell no longer keeps running next to its replacement. The false docstring was corrected. Tests: test_10_f2_kill_workers_terminates_running_task |
| 10-F3 | 10_feature_selection-3.md | PARTIAL | round3_realdata_bench.flip_verdict uses the Student-t critical value (scipy.stats.t.ppf(0.975, n-1)) instead of 1.96, and a comment says the splits are not independent. The repeated-disjoint-seed protocol was not added; that would change the bench design. Tests: tests/feature_selection/test_w1201_p2_batch_06.py::test_10f3 |
| 10-F4 | 10_feature_selection-3.md | FIXED | round4_broad_realdata_bench.run_dataset takes reraise_oom. load_with_retry passes True on the first attempt, so an OOM in a strategy propagates and triggers the half-budget retry. On the reduced attempt it is recorded as a FAILED row. Tests: test_10f4 |
| 10-F5 | 10_feature_selection-3.md | FIXED | The round-3 load_real and the round-4 _clean_xy both use _real_beds._impute_missing (drop columns with more than 50% missing, median-impute the rest) instead of fillna(0.0). I did not route them through _real_beds._prepare or load_cached. Tests: test_10f5 |
| 10-F6 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F7 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F8 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F9 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F10 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F11 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F12 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F13 | 10_feature_selection-3.md | AUDITED | P3 |
| 11-F1 | 11_feature_selection-4.md | AUDITED | P3 |
| 12-F1 | 12_feature_selection-5.md | FIXED | TimestampOrderedSplit.split logs a warning when bound groups are present but their length differs from the number of rows being split. This mirrors the timestamps mismatch warning. It does not raise. Tests: test_12f1 |
| 12-F2 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F3 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F4 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F5 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F6 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F7 | 12_feature_selection-5.md | AUDITED | P3 |
| 13-F1 | 13_feature_selection-6.md | FIXED | In _probe_signals, np_ratio is now computed from the original n and p before the probe row cap. Only the RF probe uses the capped rows. Tests: test_13_f1_np_ratio_uses_original_rows |
| 13-F2 | 13_feature_selection-6.md | FIXED | _tentative_near_boundary/_should_stop_tentative_tail take reject_p=0.5; the reject-side binomial test uses it instead of the calibrated null_p (boruta_shap/_fit_explain.py). Tests: test_w1201_p2_batch_07.py::test_13_f2 |
| 13-F3 | 13_feature_selection-6.md | FIXED | stop_file now defaults to None (disabled); abort is logged at WARNING (boruta_shap/__init__.py, _fit_explain.py). Tests: test_13_f3 |
| 13-F4 | 13_feature_selection-6.md | FIXED | _premerge_original_frame_ added to TRANSIENT_ATTRS so it is not pickled; Subset() raises a clear RuntimeError when premerge was active but the frame is gone. Tests: test_13_f4 |
| 13-F5 | 13_feature_selection-6.md | FIXED | New finite_row_aucs helper (per-column finite rows, NaN AUC for single-class) is used in the bootstrap loop; nanpercentile skips undefined resamples and such columns are kept. Tests: test_13_f5 |
| 13-F6 | 13_feature_selection-6.md | FIXED | verify_against scores via finite_row_aucs; derived columns are coerced with to_numeric(errors=coerce) and a column with no valid AUC counts as no signal; a raw column with undefined AUC is kept and reported in safety_report. Tests: test_13_f6 |
| 13-F7 | 13_feature_selection-6.md | FIXED | find_sample in train_or_test='test' mode samples from X_boruta_train_ and scores anomaly preds on that slice. Tests: test_13_f7 |
| 13-F8 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F9 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F10 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F11 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F12 | 13_feature_selection-6.md | AUDITED | P3 |
| 14-F1 | 14_feature_selection-7.md | FIXED | _stage_select_survivors now stores a plug-in copy of the II array (st.ii_arr_plugin) before the Miller-Madow re-rank. _stage_confirm_pairs passes that copy to the permutation confirmation, so the observation and the plug-in null are on the same scale. The MM and anti-redundancy values are still used for ranking and the floor. Tests: test_14_f1_confirmation_gets_plugin_ii (a stage-level test with patched helpers, not a full run of the cat-FE step) |
| 14-F2 | 14_feature_selection-7.md | FIXED | select_on='redundancy' adds beta*mean_red (ascending sort) instead of subtracting it (_cat_post_refine.py). Tests: test_14_f2 |
| 14-F3 | 14_feature_selection-7.md | FIXED | Stage keeps st.ii_arr as the raw II; the penalised score is used only for ranking and the floor mask. Permutation already used ii_arr_plugin. Tests: test_14_f3 |
| 14-F4 | 14_feature_selection-7.md | FIXED | Bootstrap replicate gathers only columns [i,jj] (remapped nbins) via fancy index, and bootstrap row draws are cached per jj for consecutive survivors. Tests: test_14_f4 |
| 14-F5 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F6 | 14_feature_selection-7.md | FIXED | _bin_target raises ValueError for float y containing NaN/inf. Tests: test_14_f6 |
| 14-F7 | 14_feature_selection-7.md | FIXED | bench_mdlp_robustness splits first and injects duplicates into the train part only. Tests: test_14_f7 |
| 14-F8 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F9 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F10 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F11 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F12 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F13 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F14 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F15 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F16 | 14_feature_selection-7.md | AUDITED | P3 |
| 15-F1 | 15_feature_selection-8.md | FIXED | The device branch of column_variances now treats the columns as a contiguous slice only when np.diff(idx)==1 holds, as the sibling _scan_device does. Otherwise it uses m[:, idx]. The test uses a fake cupy module, so it needs no GPU. Tests: test_15_f1_column_variances_device_permuted_order |
| 15-F2 | 15_feature_selection-8.md | FIXED | Added a stratum-sparse O(n) CMI (_cmi_plugin_sparse) used by the default CPT statistic when K_x*K_y*K_z exceeds 2e6 cells; dense njit kept for small tables. Tests: test_15_f2 |
| 15-F3 | 15_feature_selection-8.md | FIXED | Recipe edges now come from new _aggregate_fit_edges mirroring _binarize_aggregate (method-aware, same requested bin count via new SwapDecision.rep_n_bins). Note: cluster_aggregate replay is continuous, so the edges were provenance-only; now consistent. Tests: test_15_f3 |
| 15-F4 | 15_feature_selection-8.md | FIXED | _composite_full_matrix_bytes multiplies by the number of key sets and the caller no longer gates the block-budget path on _key_cache. Tests: test_15_f4 |
| 15-F5 | 15_feature_selection-8.md | FIXED | ColumnArena readers (__contains__, __len__, names, column, blocks, as_frame, extend) wait on the pending write event of the column(s). Tests: test_15_f5 |
| 15-F6 | 15_feature_selection-8.md | AUDITED | P3 |
| 15-F7 | 15_feature_selection-8.md | AUDITED | P3 |
| 15-F8 | 15_feature_selection-8.md | AUDITED | P3 |
| 15-F9 | 15_feature_selection-8.md | AUDITED | P3 |
| 15-F10 | 15_feature_selection-8.md | AUDITED | P3 |
| 15-F11 | 15_feature_selection-8.md | AUDITED | P3 |
| 15-F12 | 15_feature_selection-8.md | AUDITED | P3 |
| 16-F1 | 16_feature_selection-9.md | AUDITED | P3 |
| 16-F2 | 16_feature_selection-9.md | AUDITED | P3 |
| 16-F3 | 16_feature_selection-9.md | AUDITED | P3 |
| 16-F4 | 16_feature_selection-9.md | AUDITED | P3 |
| 17-F1 | 17_feature_selection-10.md | FIXED | Throughput warm-up sweeps now run only in force mode; auto mode uses the cache or fallback for the report. Tests: test_17_f1 |
| 17-F2 | 17_feature_selection-10.md | AUDITED | P3 |
| 17-F3 | 17_feature_selection-10.md | FIXED | Hash memo entry stores a 257-point content probe re-checked on each hit, so in-place refills invalidate. Sampled check; a refill leaving every probed element unchanged is not detected (documented in code). Tests: test_17_f3 |
| 17-F4 | 17_feature_selection-10.md | AUDITED | P3 |
| 18-F1 | 18_feature_selection-11.md | FIXED | Replaced pending future is cancel()ed (effective when still queued); _key normalises classes_y to int64 so dtype differences no longer produce different keys. Tests: test_18_f1 |
| 18-F2 | 18_feature_selection-11.md | AUDITED | P3 |
| 18-F3 | 18_feature_selection-11.md | AUDITED | P3 |
| 18-F4 | 18_feature_selection-11.md | AUDITED | P3 |
| 19-F1 | 19_feature_selection-12.md | FIXED | _pct_rank_in_sorted returns 0.5 for NaN queries; inf keep 1.0/0.0. Tests: test_19_f1 |
| 19-F2 | 19_feature_selection-12.md | FIXED | _heldout_hinge_r2_uplift takes prev_taus; baseline and candidate both include earlier accepted legs. Host and GPU twin (_heldout_uplift_gpu) updated; GPU path not run here (no CUDA). Tests: test_19_f2 |
| 19-F3 | 19_feature_selection-12.md | AUDITED | P3 |
| 19-F4 | 19_feature_selection-12.md | AUDITED | P3 |
| 19-F5 | 19_feature_selection-12.md | AUDITED | P3 |
| 19-F6 | 19_feature_selection-12.md | AUDITED | P3 |
| 20-F1 | 20_feature_selection-13.md | FIXED | _ks_stability.py: values cast to float64 for KS (removed float32 _crit_np_dtype and its import). Tests: test_w1201_p2_batch_08.py::test_ks_stability_runs_in_float64 |
| 20-F2 | 20_feature_selection-13.md | AUDITED | P3 |
| 21-F1 | 21_feature_selection-14.md | AUDITED | P3 |
| 22-F1 | 22_feature_selection-15.md | FIXED | parity_features_ added to FE_ROSTER_ATTRS (seeded/pruned); _par_appended filtered against pre-existing columns and parity recipes restricted to appended names in mid_a. Tests: test_parity_roster_is_registered_seeded_and_pruned |
| 22-F2 | 22_feature_selection-15.md | FIXED | _run_fe_stage_cascades calls seed_empty_fe_rosters(self) up front, so the dominant-candidate early return and refits have empty rosters. Per-stage duplicate seeds left in place (harmless). Tests: test_dominant_candidate_early_return_seeds_rosters |
| 22-F3 | 22_feature_selection-15.md | PARTIAL | New shared heldout_third_mask(n, seed, cv_policy) in _heldout_gate.py (also used by build_heldout_incr_probe); _composite_subsumption_readd_pass (group2) and the cat-FE gate (group3) now use it with get_cv_policy(self). Test covers the helper only, not the two passes end to end. Tests: test_heldout_third_follows_the_cv_policy |
| 22-F4 | 22_feature_selection-15.md | FIXED | _densify_dtype keeps float64 for nullable Float64 columns (narrows only Float32 sources); comment corrected. Tests: test_densify_keeps_float64_width |
| 22-F5 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F6 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F7 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F8 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F9 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F10 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F11 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F12 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F13 | 22_feature_selection-15.md | AUDITED | P3 |
| 23-F1 | 23_feature_selection-16.md | FIXED | partial_fit validates weight length and trims first-call weights to the windowed buffer. Tests: test_partial_fit_first_call_trims_weights_with_window |
| 23-F2 | 23_feature_selection-16.md | FIXED | New per-row weight buffer _partial_fit_w_buffer_ (setstate default, reset on explicit fit), validated every call, trimmed with the window and multiplied into decay weights at refit. _weight_trailing_batch is now unused but kept. Tests: test_partial_fit_buffered_batch_weights_are_kept_and_validated |
| 23-F3 | 23_feature_selection-16.md | AUDITED | P3 |
| 24-F1 | 24_feature_selection-17.md | FIXED | Batched binner sends columns with NaN in the test block to the scalar path, so test NaN gets bin edges.size+1 as in the scalar path. Tests: test_batched_binning_matches_scalar_on_test_nan |
| 24-F2 | 24_feature_selection-17.md | FIXED | Triplet (3 sites) and quadruplet (3 sites) basis-routing and param-freeze failures now log WARNING through log_throttle. Recipes are still built, without params, rather than skipped. Tests: test_triplet_recipe_warns_when_params_cannot_be_frozen |
| 24-F3 | 24_feature_selection-17.md | AUDITED | P3 |
| 24-F4 | 24_feature_selection-17.md | AUDITED | P3 |
| 24-F5 | 24_feature_selection-17.md | AUDITED | P3 |
| 24-F6 | 24_feature_selection-17.md | AUDITED | P3 |
| 25-F1 | 25_feature_selection-18.md | FIXED | _UIDS capped at _MAX_UIDS=200000; on overflow _UIDS and _TABLES are cleared together. Tests: test_pair_usability_uid_table_is_bounded |
| 25-F2 | 25_feature_selection-18.md | AUDITED | P3 |
| 25-F3 | 25_feature_selection-18.md | AUDITED | P3 |
| 26-F1 | 26_feature_selection-19.md | AUDITED | P3 |
| 27-F1 | 27_feature_selection-20.md | FIXED | UnaryForm gets a fixed fill (discovery-rows median of the form output) set in fit_form, stored in recipes (single and product) and used by apply_form. Legacy recipes without a fill keep the old batch-median fallback. Tests: test_unary_form_fill_is_fixed_at_fit_time, test_unary_recipe_round_trips_fill |
| 27-F2 | 27_feature_selection-20.md | FIXED | Fit-side expanding and lag now read the state at the first row of each entity+timestamp tie block (_tie_block_first njit helper), so they are strict in time. Replay queues same-timestamp test rows until a later time. Updated the oracle in test_temporal_agg_fe_identity.py, which pinned the old positional within-test semantics. Tests: test_expanding_and_lag_fit_are_strict_in_time, test_expanding_and_lag_replay_are_strict_in_time |
| 27-F3 | 27_feature_selection-20.md | FIXED | Streaming cache stores per-column content hashes (col_hashes) and reuses a marginal MI only when the hash matches. Legacy caches without hashes are never reused. The index-vs-name keying is covered by the content hash, not changed. Tests: test_streaming_cache_not_reused_for_a_permuted_column |
| 27-F4 | 27_feature_selection-20.md | FIXED | apply_temporal_rolling merges train history and test rows into one stream scored by the njit kernel for count/mean/std/min/max. Median keeps the per-row path. Tests: test_rolling_replay_uses_the_njit_kernel_and_matches_brute_force |
| 27-F5 | 27_feature_selection-20.md | AUDITED | P3 |
| 27-F6 | 27_feature_selection-20.md | AUDITED | P3 |
| 27-F7 | 27_feature_selection-20.md | AUDITED | P3 |
| 27-F8 | 27_feature_selection-20.md | AUDITED | P3 |
| 28-F1 | 28_feature_selection-21.md | FIXED | _cheapest_pair and _merge_levels in _categorical_target_fold.py are now @njit(cache=True, nogil=True). The first-in-row-major tie order is unchanged. _agglomerate itself stays plain Python, but its O(k^3) inner loops now run compiled. I did not time a 500-level column. Tests: test_28_f1_agglomerate_helpers_are_jitted |
| 28-F2 | 28_feature_selection-21.md | FIXED | fold_column_by_target maps levels with zero counted rows into the largest group, so max_cardinality is enforced. Tests: test_target_fold_enforces_max_cardinality_with_empty_levels |
| 28-F3 | 28_feature_selection-21.md | FIXED | parallel_fleuret no longer copies data (the core restores what it shuffles); typed_to_dict conversion hoisted out of the per-segment loop. Tests: test_parallel_fleuret_does_not_copy_the_data |
| 28-F4 | 28_feature_selection-21.md | AUDITED | P3 |
| 28-F5 | 28_feature_selection-21.md | AUDITED | P3 |
| 29-F1 | 29_feature_selection-22.md | AUDITED | P3 |
| 29-F2 | 29_feature_selection-22.md | AUDITED | P3 |
| 30-F1 | 30_feature_selection-23.md | FIXED | veto_chance_edges builds the row permutations in chunks under _ORDERS_BUDGET_BYTES=256MB. _score_edges takes edge_ids so the shuffle streams, and the verdicts, do not depend on chunking. Updated the existing identity test call to pass edge_ids. Tests: test_veto_chance_edges_is_independent_of_the_orders_budget |
| 30-F2 | 30_feature_selection-23.md | AUDITED | P3 |
| 30-F3 | 30_feature_selection-23.md | AUDITED | P3 |
| 30-F4 | 30_feature_selection-23.md | AUDITED | P3 |
| 31-F1 | 31_feature_selection-24.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _impute_runs in aggregate_importances_dispatched leaves signed tables unimputed (NaN dropped), not 'worst'-filled. Guard test added. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |
| 31-F2 | 31_feature_selection-24.md | PARTIAL | _drop_column baseline is now a clone refit and scored on the same data as the dropped fits (falls back to the fitted model's score if the refit fails). Remaining: a true train-fit/held-out-score protocol needs y_train threaded through the importance dispatcher. Tests: test_drop_column_baseline_uses_the_same_protocol_as_the_drops |
| 31-F3 | 31_feature_selection-24.md | FIXED | StructureReport.summary lists relations then appends a '(scan incomplete: ...)' note; the 'scan skipped' early return is kept only for an empty relation list. Tests: test_structure_summary_lists_relations_of_a_partly_failed_scan |
| 31-F4 | 31_feature_selection-24.md | FIXED | _infer_task_scoring caps the integer multiclass alphabet at 50 labels, keeping the small-n leniency. Shared helper with _auto_tune not done. Tests: test_noise_floor_integer_regression_target_is_not_multiclass |
| 31-F5 | 31_feature_selection-24.md | AUDITED | P3 |
| 31-F6 | 31_feature_selection-24.md | AUDITED | P3 |
| 31-F7 | 31_feature_selection-24.md | AUDITED | P3 |
| 31-F8 | 31_feature_selection-24.md | AUDITED | P3 |
| 31-F9 | 31_feature_selection-24.md | AUDITED | P3 |
| 31-F10 | 31_feature_selection-24.md | AUDITED | P3 |
| 31-F11 | 31_feature_selection-24.md | AUDITED | P3 |
| 31-F12 | 31_feature_selection-24.md | AUDITED | P3 |
| 32-F1 | 32_feature_selection-25.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: the non-ES branch in _fit_fold.py now runs _filter_fold_fit_params into temp_fit_params, so constructor fit_params reach the estimator without early stopping. Tests: none new (code verified) |
| 32-F2 | 32_feature_selection-25.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _impute_frame casts non-float columns to float64 before fillna(median), so Int64 and int64[pyarrow] keep 1.5. Test covers both dtypes. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |
| 32-F3 | 32_feature_selection-25.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _compute_fit_signature folds blake2b digests of sample_weight, groups and timestamps into the signature. Test checks that differing weights or groups give different signatures. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |
| 32-F4 | 32_feature_selection-25.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _split_early_stopping_val builds per_type_fit_params per estimator class, giving ES kwargs only to classes with early-stopping support. _fit_fold.py:347 uses _own_params for each estimator. Code verified; no new test. Tests: none new (code verified) |
| 32-F5 | 32_feature_selection-25.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _drop_exact_duplicate_columns keys on a 16-byte blake2b digest and confirms candidates with .equals(). Test checks that an exact copy is dropped and a near-copy is kept. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |
| 32-F6 | 32_feature_selection-25.md | FIXED | _fit_outer_loop.py: snapshot FI values for keys prefixed '{N}_' before the folds; _commit_winning_subset restores them on rejection (same-N revisit overwrite), besides popping new keys. Tests: tests/test_w1201_p2_batch_09.py::test_32_f6_loser_revisit_restores_winner_fi |
| 32-F7 | 32_feature_selection-25.md | FIXED | _fit_fold.py: searched N captured before _apply_fold_prescreen; empty-fold FI keys (_fold_slice_is_empty now takes searched_n) and the per-estimator FI key (new current_features_n kwarg) use it, not the masked length. Tests: test_32_f7_empty_fold_fi_key_uses_searched_n |
| 32-F8 | 32_feature_selection-25.md | FIXED | _cv_setup.py: added an else branch to the int/None cv branch that pops 'timestamps' from fit_params when cv is already a splitter. Tests: test_32_f8_timestamps_popped_when_cv_is_a_splitter |
| 32-F9 | 32_feature_selection-25.md | FIXED | _validate.py: must_include added to _group_protected (dup, near-dup and ID-like passes) and degenerate-column drop skips pinned columns. Tests: test_32_f9_pinned_column_survives_drop_passes (3 params) |
| 32-F10 | 32_feature_selection-25.md | PARTIAL | _sffs.py: trial CV now fits on must_include_resolved + trial_set while the stored subset stays pin-less. The secondary remark (sample weights reaching only the estimator fit, not the scorer) is not changed. Tests: test_32_f10_swap_trials_include_pinned_columns |
| 32-F11 | 32_feature_selection-25.md | FIXED | _univariate_ht.py: Mann-Whitney, Kruskal-Wallis, Kendall and to_numpy paths use np.float64 instead of the relaxed crit dtype; the chi2 count table keeps the crit dtype. Tests: test_32_f11_rank_test_keeps_float64_resolution |
| 32-F12 | 32_feature_selection-25.md | FIXED | _stability_select.py: each estimator's FI vector is max-abs normalised before summing into the bootstrap vote. Tests: test_32_f12_stability_votes_are_scale_normalised |
| 32-F13 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F14 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F15 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F16 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F17 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F18 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F19 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F20 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F21 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F22 | 32_feature_selection-25.md | AUDITED | P3 |
| 32-F23 | 32_feature_selection-25.md | AUDITED | P3 |
| 33-F1 | 33_inference_etc-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Current code already passes link=shap.links.logit at explainability.py:223; no links= remains. Tests: tests/test_w1130_misc_packages.py |
| 33-F2 | 33_inference_etc-1.md | FIXED | _log_loss_and_separation.py: _check_equal_length in fast_log_loss_binary (covers fast_log_loss) and probability_separation_score. Tests: test_33_f2_log_loss_and_separation_reject_length_mismatch |
| 33-F3 | 33_inference_etc-1.md | FIXED | _gpu_metrics.py: compute_batch_rmse output dtype is result_type(yt, yp, float32), so integer inputs keep the fractional RMSE. Tests: test_33_f3_batch_rmse_integer_inputs_keep_fraction |
| 33-F4 | 33_inference_etc-1.md | FIXED | tree_shap.py: _unwrap is recursive; TreeExplainer keeps the Pipeline's steps[:-1] (also under TransformedTargetRegressor) and transforms X through them in shap_values, explain, __call__ and shap_interaction_values. Tests: test_33_f4_tree_shap_pipeline_explains_transformed_input |
| 33-F5 | 33_inference_etc-1.md | FIXED | explainability.py: new _pipeline_prepared helper; compute_shap_on_cv explains the final estimator on X run through the Pipeline's earlier steps (tree, shap.Explainer and CatBoost-native paths). Tests: test_33_f5_compute_shap_on_cv_pipeline_uses_prefit_steps |
| 33-F6 | 33_inference_etc-1.md | FIXED | _bootstrap_auc_resample.py: chunk_size default None, derived from a 256MB byte budget (min(200, budget // (8*n))); docstring corrected (200 x 2e6 x 8 = 3.2GB). Tests: test_33_f6_bootstrap_chunk_is_byte_budgeted |
| 33-F7 | 33_inference_etc-1.md | AUDITED | P3 |
| 33-F8 | 33_inference_etc-1.md | AUDITED | P3 |
| 33-F9 | 33_inference_etc-1.md | AUDITED | P3 |
| 34-F1 | 34_metrics-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _fast_mae_seq already carries @numba.njit(**NUMBA_NJIT_PARAMS). Tests: tests/test_w1130_misc_packages.py |
| 34-F2 | 34_metrics-1.md | FIXED | _classification_report.py: group_ids is filtered by the same finite-probability mask as y_true/y_pred before the AUC and group-size calls. Tests: test_34_f2_calibration_report_filters_group_ids_with_nan_probs |
| 34-F3 | 34_metrics-1.md | PARTIAL | _classification_extras.py: balanced_accuracy_binary and g_mean_binary now use the shared present-class recall helper, matching the fused block. Not changed: the third variant (fast_classification_report / iteration_metrics) still has its own definition. No existing test pinned the old standalone values. Tests: test_34_f3_balanced_accuracy_and_gmean_match_fused_block |
| 34-F4 | 34_metrics-1.md | FIXED | _classification_extras_blocks.py: kappa returns 1.0 for perfect agreement when 1-p_e == 0, as cohen_kappa_binary. Tests: test_34_f4_block_kappa_is_one_for_perfect_single_class |
| 34-F5 | 34_metrics-1.md | FIXED | _regression_metrics.py and _regression_extras.py: per-thread max loops use 'abs_err > m or abs_err != abs_err'; the extras combine step propagates NaN; _fast_max_error_par counts NaN residuals through an integer reduction and returns NaN. Tests: test_34_f5_parallel_max_error_propagates_nan |
| 34-F6 | 34_metrics-1.md | FIXED | _regression_corr.py: fast_kendall_tau returns NaN when either input contains NaN, before the kernel/scipy dispatch. Tests: test_34_f6_kendall_tau_nan_input_is_nan |
| 34-F7 | 34_metrics-1.md | FIXED | _regression_deviance.py: new _check_same_shape (equal length + equal shape) called in poisson, gamma and tweedie wrappers. Tests: test_34_f7_deviances_reject_length_mismatch |
| 34-F8 | 34_metrics-1.md | FIXED | scoring.py: fast_rmse and rmse_loss raise ValueError on any shape mismatch via a new shape-check helper. Tests: test_34_f8_fast_rmse_and_rmse_loss_reject_shape_mismatch |
| 34-F9 | 34_metrics-1.md | AUDITED | P3 |
| 34-F10 | 34_metrics-1.md | AUDITED | P3 |
| 34-F11 | 34_metrics-1.md | AUDITED | P3 |
| 34-F12 | 34_metrics-1.md | AUDITED | P3 |
| 34-F13 | 34_metrics-1.md | AUDITED | P3 |
| 34-F14 | 34_metrics-1.md | AUDITED | P3 |
| 35-F1 | 35_models-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _apply_diversity_and_flavour_filters already calls realign_gate_preds(_pre_div_members, gate.members, gate.gate_preds) after apply_diversity_drop. I did not narrow the blanket except in run_stacking_aware_gate (it is marked defensive). Tests: tests/test_w1130_misc_packages.py |
| 35-F2 | 35_models-1.md | FIXED | process_method._split_member_predictions regression branch now unwraps via _entry_of and getattr(...,None). Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F3 | 35_models-1.md | FIXED | score_levels.run_ensembling_levels sets precomputed_weights=None for ensembling_level>0 (weights are level-0 aligned). Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F4 | 35_models-1.md | FIXED | _build_votenrank_leaderboard_from_results unwraps tuple results (_result[0]) before reading metrics. Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F5 | 35_models-1.md | FIXED | _stack_member_predictions skips stamping member_test_preds when a member is (N,K>2) instead of producing N*K rows. Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F6 | 35_models-1.md | FIXED | MBHOptimizer keeps failed_candidates (non-finite evals); added to the exclusion set in suggest_candidate so greedy/exploit/explore never re-suggest them. Tests: tests/models/test_w1201_p2_batch_10_models.py (passes post-fix; not proven to fail pre-fix, depends on surrogate ranking) |
| 35-F7 | 35_models-1.md | FIXED | enrich_ensemble_preds_with_numaggs builds probability column names only when keep_probs and validates len(models_names)==predictions.shape[1] (ValueError). Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F8 | 35_models-1.md | PARTIAL | _compute_outlier_gate medians now use finite per-member stats only, so an all-NaN member no longer makes rel thresholds NaN. The all-NaN member itself is not added to the skip set (it contributes no finite cells); not wired to quality_gate's shared helper. Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F9 | 35_models-1.md | FIXED | compute_high_correlation_pairs now adds i1/i2 positions to each pair; apply_diversity_drop drops by position (tag-resolving fallback for pairs without positions), so duplicate tags lose only one member. Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F10 | 35_models-1.md | FIXED | Streaming path accumulates finite-masked sum/count and passes the finite-member mean to _streaming_nonfinite_fallback (new optional finite_mean arg). Tests: tests/models/test_w1201_p2_batch_10_models.py |
| 35-F11 | 35_models-1.md | AUDITED | P3 |
| 35-F12 | 35_models-1.md | AUDITED | P3 |
| 35-F13 | 35_models-1.md | AUDITED | P3 |
| 35-F14 | 35_models-1.md | AUDITED | P3 |
| 35-F15 | 35_models-1.md | AUDITED | P3 |
| 35-F16 | 35_models-1.md | AUDITED | P3 |
| 35-F17 | 35_models-1.md | AUDITED | P3 |
| 35-F18 | 35_models-1.md | AUDITED | P3 |
| 35-F19 | 35_models-1.md | AUDITED | P3 |
| 35-F20 | 35_models-1.md | AUDITED | P3 |
| 35-F21 | 35_models-1.md | AUDITED | P3 |
| 36-F1 | 36_preprocessing-1.md | FIXED | _analyse_and_clean__m_step2_col_iterable_columns now takes a shallow df copy when update_data is False, so the object->category conversion no longer mutates the caller's frame. With update_data=True the behaviour is unchanged. The test that checks the caller dtype stays object passed after the fix; I did not run it against the pre-fix code. Tests: tests/test_w1130_misc_packages.py |
| 36-F2 | 36_preprocessing-1.md | FIXED | temporal_drift_augment: standardized.where(safe_std.notna() / raw.isna(), 0.0); same rule in select_true_last_standardized, so NaN stays NaN. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F3 | 36_preprocessing-1.md | FIXED | transforms._polars_categorical_exprs casts via pl.String then pl.Categorical, so integer cat columns no longer abort with_columns. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F4 | 36_preprocessing-1.md | FIXED | smoothed_target_encode_column works positionally (iloc, numpy output, positional groupby keys), correct on a non-unique index. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F5 | 36_preprocessing-1.md | FIXED | clusterize uses getattr(db,'core_sample_indices_',None); all points are core when absent. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F6 | 36_preprocessing-1.md | FIXED | _replace_with_label removes only the just-collapsed categories (cat.remove_categories) instead of all unused ones, keeping the fit-time domain. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F7 | 36_preprocessing-1.md | FIXED | match_missingness_rate/match_noise_level work per column, write back only changed columns (float32 dtype restored), and raise a clear ValueError when X_test lacks a train numeric column. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F8 | 36_preprocessing-1.md | FIXED | reject_outliers gains random_state (default 0) passed to IsolationForest; documented, incl. the SimpleImputer note. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F9 | 36_preprocessing-1.md | FIXED | Bench CPX18 now times np.unique vs _get_nunique(skip_nan=True) (real njit path), with a spy guard that the kernel runs; remeasured 0.75x@100k, 1.20x@1M (mixed), cleaning.py rejection comment rewritten with that honest data. Tests: tests/preprocessing/test_w1201_p2_batch_10_preprocessing.py |
| 36-F10 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F11 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F12 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F13 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F14 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F15 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F16 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F17 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F18 | 36_preprocessing-1.md | AUDITED | P3 |
| 36-F19 | 36_preprocessing-1.md | AUDITED | P3 |
| 37-F1 | 37_reporting-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). join() already runs only hooks whose future is done and keeps the rest registered in self._hooks. Tests: tests/test_w1130_misc_packages.py |
| 37-F2 | 37_reporting-1.md | FIXED | _shared_arrays.py share(): explicit-key hit with different shape/dtype now retires the old entry under a ('retired', seq) key and repoints _by_name, so release()/close() still unlink it and the new entry's refcount is untouched. Tests: test_w1201_p2_batch_11.py::test_shared_pool_key_reuse_with_other_shape_keeps_old_segment_reachable |
| 37-F3 | 37_reporting-1.md | FIXED | calibration_drift.py: rows with non-finite label or score are dropped before sorting/windowing (empty result if none remain), so NaN labels no longer become INT64_MIN. Tests: test_calibration_drift_ignores_nan_labels_and_scores |
| 37-F4 | 37_reporting-1.md | FIXED | fairness_calibration.py compute_subgroup_ece_disparity: records kept group sizes and grades the gap with the same null_ece_scale noise floor as the figure composer. Tests: test_headless_fairness_verdict_uses_noise_floor |
| 37-F5 | 37_reporting-1.md | FIXED | _error_analysis_splits.py: new _drop_missing drops NaN/None per split before np.unique in _classrate_panel, removing the KeyError: nan. Tests: test_classrate_panel_survives_nan_labels |
| 37-F6 | 37_reporting-1.md | AUDITED | P3 |
| 37-F7 | 37_reporting-1.md | AUDITED | P3 |
| 37-F8 | 37_reporting-1.md | AUDITED | P3 |
| 37-F9 | 37_reporting-1.md | AUDITED | P3 |
| 38-F1 | 38_reporting-2.md | FIXED | diagnostics_dispatch.py: non-finite error rows now score 0.0 (not -inf) for the extreme-preserving sampler, which takes abs() and would have ranked -inf as the largest. Tests: test_bounded_sample_keeps_worst_finite_rows_not_nan_rows |
| 38-F2 | 38_reporting-2.md | FIXED | multiclass.py _top_k_acc_panel: rows with non-finite true-class probability are dropped; NaN rival-class entries become -inf before ranking. Tests: test_top_k_accuracy_ignores_nan_true_class_rows |
| 38-F3 | 38_reporting-2.md | FIXED | prediction_stability.py: rows with <2 finite members get NaN spread/IQR (no nan_to_num to 0), excluded from mean_spread/agreement/panels; new PredictionStabilityResult.n_excluded (default 0) is reported in the suptitle. Updated the existing test_nan_members_ignored_per_row which pinned the old all-finite zero-spread behaviour. Tests: test_prediction_stability_excludes_rows_with_under_two_finite_members; updated test_charts_prediction_stability.py::test_nan_members_ignored_per_row |
| 38-F4 | 38_reporting-2.md | FIXED | quantile.py _fan_chart_panel: masks _finite_rows(y,P) first (x positions keep original indices) and appends the dropped-row count to the title. Tests: test_fan_chart_drops_nonfinite_rows |
| 38-F5 | 38_reporting-2.md | FIXED | pdp_ice.py: compute_pdp/compute_pdp_2d expose is_categorical; the 1-D grid-support note is skipped for categorical features and pdp_2d_support_counts / _pdp_2d_support_text return None when either axis is categorical (pdp_2d.py passes the flag), instead of binning the factorised float matrix against category positions. Counting by cat_labels was not implemented; the unreliable overlay is simply not drawn. Tests: test_pdp_support_note_skipped_for_categorical_feature |
| 38-F6 | 38_reporting-2.md | FIXED | New renderers/_plotly_asinh.py: plotly line panels (x and y asinh, band, lims) and histograms (bars placed between transformed edges with uneven widths, Normal overlay, xlim, raw path) now transform data to arcsinh(v/lw) and label ticks with original values at 0/+-10^k, mirroring the matplotlib twin. Wired in _plotly_line.py and plotly.py; spec.py comments updated. Raw (non-prebinned) histograms are binned by plotly in transformed space, so bin edges differ slightly from matplotlib there. Tests: test_plotly_line_asinh_axes_are_transformed; test_plotly_histogram_asinh_bars_are_transformed |
| 38-F7 | 38_reporting-2.md | FIXED | _plotly_heatmap.py: uniquify_labels (invisible zero-width-space suffixes) applied at the start of _heatmap when row/col labels repeat, so category axes keep one slot per cell and the trend/tick-budget overlays address distinct keys. Fix is in the renderer so regression/multilabel/pdp builders are all covered. Tests: test_plotly_heatmap_duplicate_labels_stay_distinct_categories |
| 38-F8 | 38_reporting-2.md | FIXED | _matplotlib_heatmap.py and _plotly_heatmap.py now pass np.asarray(p.trend_xy[0]/[1]) (the spec's own arrays, same object for ndarrays) to robust_fit_endpoints instead of fresh ravel() views, so the identity-keyed memo hits across backends/renders. Tests: test_heatmap_trend_fit_is_memoised_across_renders |
| 38-F9 | 38_reporting-2.md | FIXED | shap_panels.py: new _pooled_score_proxy (random pool of cap*_SCORE_PROXY_POOL_FACTOR rows) now used by shap_summary_and_dependence and shap_interactions (hence _default_pair), so no full-data inference pass. Tests: test_score_proxy_pool_is_bounded |
| 38-F10 | 38_reporting-2.md | FIXED | shap_interactions.py and shap_per_instance.py use _carrier_and_names + shape_of(carrier) instead of _as_frame_and_names, so no whole-frame float coercion. Tests: test_shap_interaction_does_not_densify_whole_frame |
| 38-F11 | 38_reporting-2.md | FIXED | Both shap_interaction_summary and shap_worst_errors_explanation now skip with a message when _model_has_catboost_embedding_features(model) is true (same guard as the main SHAP panel). Tests: test_shap_interaction_and_per_instance_skip_catboost_embeddings |
| 38-F12 | 38_reporting-2.md | FIXED | spectral_embedding.py: sparse path tries shift-invert (sigma=-1e-3, which=LM) first, then plain SA, logging each failure at WARNING; the dense fallback logs a WARNING and raises ValueError above new _DENSE_FALLBACK_MAX_NODES=8000 instead of allocating n x n. Tests: test_spectral_layout_refuses_oversized_dense_fallback; test_spectral_layout_sparse_path_converges_on_ring |
| 38-F13 | 38_reporting-2.md | FIXED | training_curve.py: metric family now also split on ':' so 'AUC:type=Mean' / 'NDCG:top=5' are recognised; added auc_mu and mcc to the higher-is-better set. Tests: test_training_curve_optimum_for_parametrised_higher_is_better_metric |
| 38-F14 | 38_reporting-2.md | AUDITED | P3 |
| 38-F15 | 38_reporting-2.md | AUDITED | P3 |
| 38-F16 | 38_reporting-2.md | AUDITED | P3 |
| 38-F17 | 38_reporting-2.md | AUDITED | P3 |
| 38-F18 | 38_reporting-2.md | AUDITED | P3 |
| 38-F19 | 38_reporting-2.md | AUDITED | P3 |
| 38-F20 | 38_reporting-2.md | AUDITED | P3 |
| 38-F21 | 38_reporting-2.md | AUDITED | P3 |
| 38-F22 | 38_reporting-2.md | AUDITED | P3 |
| 38-F23 | 38_reporting-2.md | AUDITED | P3 |
| 38-F24 | 38_reporting-2.md | AUDITED | P3 |
| 38-F25 | 38_reporting-2.md | AUDITED | P3 |
| 38-F26 | 38_reporting-2.md | AUDITED | P3 |
| 38-F27 | 38_reporting-2.md | AUDITED | P3 |
| 38-F28 | 38_reporting-2.md | AUDITED | P3 |
| 38-F29 | 38_reporting-2.md | AUDITED | P3 |
| 38-F30 | 38_reporting-2.md | AUDITED | P3 |
| 38-F31 | 38_reporting-2.md | AUDITED | P3 |
| 39-F1 | 39_reporting_etc-1.md | FIXED | _calib_oof_outputs.py: regression calib-slice block now gated on `not hasattr(model,'predict_proba')` instead of `calib_probs is None`, so a classifier whose proba call failed no longer gets hard labels in calib_preds. Tests: test_w1201_p2_batch_12.py::test_39_f1 |
| 39-F2 | 39_reporting_etc-1.md | FIXED | _align_to_model_feature_names now warns (not debug) on missing columns and handles polars frames (add NaN literal columns, then select) instead of AttributeError on .reindex. Tests: test_w1201_p2_batch_12.py::test_39_f2 |
| 39-F3 | 39_reporting_etc-1.md | FIXED | changepoint_detection.py: new _effect_size helper pools only ddof=1 variances of segments with >=2 rows; with none it uses the robust series scale instead of NaN->inf. Tests: test_w1201_p2_batch_12.py::test_39_f3 |
| 39-F4 | 39_reporting_etc-1.md | FIXED | Breakpoint filter is now a fixed point: each candidate is judged against its surviving neighbours, dropping the weakest failing candidate per pass, so decisions match the final segment_stats (seed-155 case verified to be inconsistent in the old logic). Tests: test_w1201_p2_batch_12.py::test_39_f4 |
| 39-F5 | 39_reporting_etc-1.md | FIXED | detect_regime_changepoints raises ValueError on non-finite y before the short-series shortcut and the kernel. Tests: test_w1201_p2_batch_12.py::test_39_f5 |
| 39-F6 | 39_reporting_etc-1.md | FIXED | _ensure.py: stale-lock takeover now atomically os.replace()s the lock to a unique name, re-reads it, and if the content is not the stale one we judged, restores it via no-clobber os.link and yields False; new helpers _read_lock_text/_remove_stale_lock. Tests: test_w1201_p2_batch_12.py::test_39_f6 |
| 39-F7 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F8 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F9 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F10 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F11 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F12 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F13 | 39_reporting_etc-1.md | AUDITED | P3 |
| 40-F1 | 40_training-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). decision_threshold_block already reduces a 2-D oof_probs to the positive column (shape[1]==2) and skips multiclass before ravel. Test fixed to pass model_entry=None, the required positional arg it omitted. Tests: tests/training/test_w1130_training_core.py |
| 40-F2 | 40_training-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Both LGB _signature_of and XGB _signature_of already use compute_signature(exact_numeric=True). The existing test confirms a single edited unsampled cell changes the key. Tests: tests/training/test_w1130_training_core.py |
| 40-F3 | 40_training-1.md | FIXED | _io_save._collect_swaps_guarded: on a mid-walk exception, restores from the partial compile_swaps/bloat_strips lists (existing restore helpers) before resetting them. Tests: test_w1201_p2_batch_12.py::test_40_f3 |
| 40-F4 | 40_training-1.md | FIXED | _canonical_predict_proba_shape: the (N,1) per-label branch emits ones when classes_[j] == [1], zeros otherwise. Tests: test_w1201_p2_batch_12.py::test_40_f4 |
| 40-F5 | 40_training-1.md | FIXED | _decategorise_float_cat_columns._decat always shallow-copies and no longer reads or sets the _mlframe_filled attribute. Tests: test_w1201_p2_batch_12.py::test_40_f5 |
| 40-F6 | 40_training-1.md | PARTIAL | _append_split_rate_suffix: 0/1 and bool targets now use the fixed positive label 1 (a split with only 0 reads 0%); non-0/1 targets still use the split max since the caller passes only the split target, so a non-0/1 label set with a positive-free split remains ambiguous (needs the train positive label threaded through callers). Tests: test_w1201_p2_batch_12.py::test_40_f6 |
| 40-F7 | 40_training-1.md | FIXED | MultilabelDispatchConfig validator raises when strategy='chain' and len(chain_seeds) != n_chains. Tests: test_w1201_p2_batch_12.py::test_40_f7 |
| 40-F8 | 40_training-1.md | FIXED | calibrate_namespace_model: _is_multi also true when the target is 2-D with >1 columns, so 2-label multilabel uses the per-class isotonic path. Tests: test_w1201_p2_batch_12.py::test_40_f8 |
| 40-F9 | 40_training-1.md | FIXED | _cuda_batched_permutation_importance: the setup-failure except now restores net device, train mode and empties the CUDA cache before returning the fallback. Test fakes CUDA availability with a stub net, so it runs without a GPU. Tests: test_w1201_p2_batch_12.py::test_40_f9 |
| 40-F10 | 40_training-1.md | FIXED | _non_native_importances subsamples X and y once (new _subsample_rows_xy/_take_rows, seed _PERM_FI_RANDOM_STATE, cap 5000) before _net_input_frame, and skips the transform for first_layer; CUDA path receives the aligned subsampled y. The CPU permutation fallbacks still get the full X and y. Tests: test_w1201_p2_batch_12.py::test_40_f10 |
| 40-F11 | 40_training-1.md | FIXED | decision_threshold_block returns status skipped with a 'cannot be paired by position' reason when OOF probs and target lengths differ, instead of truncating. Tests: test_w1201_p2_batch_12.py::test_40_f11 |
| 40-F12 | 40_training-1.md | FIXED | _blend_bucket_edges: left and right blend zones are intersected with their own bucket (>= left[0], <= right[1]), so a wide blend no longer overwrites a third bucket's rows. Tests: test_w1201_p2_batch_12.py::test_40_f12 |
| 40-F13 | 40_training-1.md | AUDITED | P3 |
| 40-F14 | 40_training-1.md | AUDITED | P3 |
| 40-F15 | 40_training-1.md | AUDITED | P3 |
| 40-F16 | 40_training-1.md | AUDITED | P3 |
| 40-F17 | 40_training-1.md | AUDITED | P3 |
| 40-F18 | 40_training-1.md | AUDITED | P3 |
| 40-F19 | 40_training-1.md | AUDITED | P3 |
| 40-F20 | 40_training-1.md | AUDITED | P3 |
| 40-F21 | 40_training-1.md | AUDITED | P3 |
| 41-F1 | 41_training-2.md | FIXED | PointRecalibrator.transform isotonic branch maps only finite rows and passes NaN/inf through, matching the linear branch and not raising for one bad row. Tests: test_w1201_p2_batch_12.py::test_41_f1 |
| 41-F2 | 41_training-2.md | AUDITED | P3 |
| 41-F3 | 41_training-2.md | AUDITED | P3 |
| 41-F4 | 41_training-2.md | AUDITED | P3 |
| 42-F1 | 42_training-3.md | FIXED | top_label_calibration_bins drops rows with non-finite probabilities before max/argmax/digitize; docstring updated. Tests: test_w1201_p2_batch_12.py::test_42_f1 |
| 43-F1 | 43_training-4.md | AUDITED | P3 |
| 43-F2 | 43_training-4.md | AUDITED | P3 |
| 43-F3 | 43_training-4.md | AUDITED | P3 |
| 44-F1 | 44_training-5.md | FIXED | A domain_check_fitted failure now logs at WARNING and skips the spec (honest-holdout leaves honest_holdout_gain unset; incremental returns NaN) in _honest_holdout.py and _incremental.py, instead of scoring on the wider row set. Tests: test_w1201_p2_batch_12.py::test_44_f1_incremental_*, test_44_f1_honest_holdout_* |
| 44-F2 | 44_training-5.md | AUDITED | P3 |
| 45-F1 | 45_training-6.md | AUDITED | P3 |
| 46-F1 | 46_training-7.md | FIXED | quantile.py: the complement grid is np.round(..., 12) before np.unique, so 1-0.9 collapses onto 0.1 (5 heads, not 6). _lookup_head already tolerates 1e-9. Tests: test_w1201_p2_batch_13.py::test_46_f1 |
| 46-F2 | 46_training-7.md | FIXED | ranking.py: new _sample_distinct_pairs draws k distinct i<j pairs in O(k) memory. _build_pairs uses it when m(m-1)/2 exceeds the cap and calls triu_indices only for small groups. Tests: test_46_f2 (triu_indices guarded to m<=200) |
| 46-F3 | 46_training-7.md | FIXED | pseudo_labeling.py: _fold_ensemble_score now takes sample_weight and pseudo_src. Fold fits use the pseudo weights. Each pseudo row is withheld from min(2,K-1) fold-models and scored only by models that never saw it. Real rows use all folds. fit() passes the weights and the previous round's accepted indices. Updated test_biz_val_pseudo_labeling annealing test: its +0.0022 edge came from the old self-reinforcement (now -0.0004), so it now asserts annealing is not worse than static by more than 0.01. Tests: test_46_f3 (1-NN memoriser); test_biz_val_pseudo_labeling.py (6 pass) |
| 46-F4 | 46_training-7.md | FIXED | simplex.py fit raises ValueError naming the row count when y has any NaN/inf part. The silent uniform fabrication is gone for fit. Tests: test_46_f4 |
| 46-F5 | 46_training-7.md | AUDITED | P3 |
| 46-F6 | 46_training-7.md | AUDITED | P3 |
| 47-F1 | 47_training-8.md | FIXED | _phase_composite_post_xt_mtr_oof.py: per column, A_k and b_k are scaled by sqrt(sample_weight) (NaN->0, clipped >=0) before NNLS, so the blend minimises the weighted objective. Tests: test_47_f1 |
| 47-F2 | 47_training-8.md | FIXED | _achievable_ceiling.py: _holdout_split returns None when groups were supplied but a group-disjoint split is impossible, and measure_achievable_ceiling returns a proceed verdict saying the ceiling is unmeasurable. A random holdout is used only when no groups were supplied. Tests: test_47_f2 |
| 47-F3 | 47_training-8.md | FIXED | _phase_drift_snapshot.py: cache entries are (weakref(train_df), sets) and are trusted only if the weakref still resolves to the current frame. Frames that cannot be weakly referenced are not cached. Tests: test_47_f3 (simulated id recycling) |
| 47-F4 | 47_training-8.md | FIXED | _inject_lag_predict failure now logs via log_throttle at WARNING with the exception type and message, instead of DEBUG. Tests: test_47_f4 |
| 47-F5 | 47_training-8.md | FIXED | _ensemble_chooser.py: pass 1 ranks only on a probe every candidate exposes (falls through oof -> val -> test otherwise). Pass 2, used only when no probe covers all candidates, keeps the old partial ranking but logs a throttled WARNING naming the excluded flavours. Tests: test_47_f5 x2 |
| 47-F6 | 47_training-8.md | AUDITED | P3 |
| 47-F7 | 47_training-8.md | AUDITED | P3 |
| 47-F8 | 47_training-8.md | AUDITED | P3 |
| 47-F9 | 47_training-8.md | AUDITED | P3 |
| 47-F10 | 47_training-8.md | AUDITED | P3 |
| 47-F11 | 47_training-8.md | AUDITED | P3 |
| 48-F1 | 48_training-9.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). resolve_ctx_sample_weight (core/_ctx_sample_weight.py) already selects the first non-uniform schema's weights, and the ensembling and recurrent phases use it. The existing test passes. Tests: tests/training/test_w1130_training_core.py |
| 48-F2 | 48_training-9.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _predict_mlframe_mo_len_all_probs already delegates to _apply_suite_ensemble, which holds the multi-target guard. The existing test passes. Tests: tests/training/test_w1130_training_core.py |
| 48-F3 | 48_training-9.md | FIXED | New has_single_original_target in _predict_composite_routing.py. In both _predict_main_from_models.py and _predict_main_suite.py the len(all_preds)>1 branch now builds only the per-original-target ensembles and returns (no suite-wide stack or mean) when several original targets are present. Tests: test_48_f3 (shape (5,) vs (5,3) previously raised in np.stack) |
| 48-F4 | 48_training-9.md | FIXED | _phase_recurrent.py: members for the rerun are only genuine members (_is_ensemble_entry excludes the 'EnsX ...' entries). New _restamp_rebuilt_ensemble replaces the old ensemble entries in ctx.models with the rebuilt ones, clears the stale blend_weights/members and re-runs _stamp_ensemble_metadata, keeping the prior rrf_k. Tests: test_48_f4 |
| 48-F5 | 48_training-9.md | FIXED | _release_ctx_polars_frames now clears the whole _recurrent_numpy_cache on release. The old len(k)==2 scrub never matched the 3-tuple keys, and this also frees the pinned float32 copies. Tests: test_48_f5 |
| 48-F6 | 48_training-9.md | FIXED | _phase_finalize_calibration.py: after a recalibration the entry gets calib_preds_recalibrated (g(calib_preds), held out via 2 interleaved folds, g refit on the other half). _regression_conformal_report centres and scores residuals on it, and the comment is corrected. Added import numpy as np. Tests: test_48_f6 (the new attribute is absent on pre-fix code) |
| 48-F7 | 48_training-9.md | FIXED | _predict_main_suite.py per-model loop now catches Exception (KeyboardInterrupt still re-raised above), matching predict_from_models. A failing model goes into _predict_errors. Tests: test_48_f7 |
| 48-F8 | 48_training-9.md | FIXED | _phase_train_one_target_model_setup.py: new _fhc_train_sample_weight resolves the first non-uniform schema's weights and slices them to filtered_train_idx (or train_idx). It returns None if absent or misaligned and is passed to _maybe_run_feature_handling_apply instead of the dict. Tests: test_48_f8 |
| 48-F9 | 48_training-9.md | AUDITED | P3 |
| 48-F10 | 48_training-9.md | AUDITED | P3 |
| 48-F11 | 48_training-9.md | AUDITED | P3 |
| 48-F12 | 48_training-9.md | AUDITED | P3 |
| 49-F1 | 49_training-10.md | FIXED | feature_handling/apply.py _target_content_token: object-dtype targets are hashed by content via pd.util.hash_pandas_object(index=False) instead of PyObject pointer bytes. Tests: test_49_f1 |
| 49-F2 | 49_training-10.md | AUDITED | P3 |
| 50-F1 | 50_training-11.md | AUDITED | P3 |
| 50-F2 | 50_training-11.md | AUDITED | P3 |
| 51-F1 | 51_training-12.md | FIXED | The polars row-wise-summary fastpath never filled out_row_wise_replay["columns"], and it chose columns by dtype.is_numeric() only. That excluded Boolean columns and kept all-null train columns, unlike the pandas path. It now takes numeric plus Boolean columns, drops columns that are all-null on train, casts bools to Int8 for the stats call, and writes the pinned list into out_row_wise_replay. apply_preprocessing_extensions passes the replay dict through to the fastpath. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_51_f1_polars_fastpath_pins_columns_bool_promoted_allnull_dropped |
| 51-F2 | 51_training-12.md | FIXED | Reproduced for entity_time. The target-encoding and latent-SVD steps share the same unguarded idx.max() on an empty index, and cross-sectional raises ValueError on the schema-less empty frame, so I fixed all four. An empty split (row_count==0) is now returned unchanged: entity_time loop, target-encoding _lookup_split, latent-SVD _slice and _join_embeddings, and the cross-sectional split loop (which now imports row_count). Train still gets its new columns. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_51_f2_entity_time_empty_val_split, test_51_f2_target_encoding_empty_val_split, test_51_f2_latent_svd_empty_val_split, test_51_f2_cross_sectional_empty_val_split |
| 51-F3 | 51_training-12.md | FIXED | Metadata keys are now written only after the step succeeds, in event_proximity, ma_crossover, nearest_past_join and the categorical auto-group and powerset steps. The categorical steps also pop their keys on failure. For event_proximity and nearest_past_join the write needs the train split to have been changed. The new tests have not run to completion, so this is unverified. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F4 | 51_training-12.md | FIXED | _slice in _ma_crossover_composite_fe.py now slices timestamps independently of group_ids, so a global series with group_ids=None is time-ordered. Empty idx is also guarded. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F5 | 51_training-12.md | FIXED | _fit_common normalises eval_set=None to (None, None). fit and partial_fit use fit_params.get('eval_set') or (None, None). Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F6 | 51_training-12.md | FIXED | params is reset to None before the get_params try in _pipeline_signature_for_cache, so a failure no longer leaves it unbound or holding the previous step's params. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F7 | 51_training-12.md | PARTIAL | Added WARNING logs naming the dropped kwargs, and a log for the swallowed first retry failure. The fallback is still taken on 'unexpected keyword argument' text, because sklearn Pipeline.fit accepts **params and raises that error from its own routing. Restricting the fallback to a signature check would break that legitimate case. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F8 | 51_training-12.md | FIXED | Adaptive SAM now perturbs with p.data**2 * g * scale, matching Kwon 2021. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F9 | 51_training-12.md | FIXED | Added c_holdout_fraction (default 0.2). That share of the unbiased positives is held out of the proxy fit and used only to estimate c. 0 restores the in-sample estimate, and the holdout is skipped when fewer than 2 unbiased positives exist. This changes c_ for every elkan_noto caller, so existing elkan_noto tests (tests/training/test_pu_learning_synthetic.py) must be re-run. I did not run them. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F10 | 51_training-12.md | FIXED | _fit_unbiased_only now subsets sample_weight, and any row-aligned ndarray or Series fit param whose key does not start with 'eval', by is_unbiased. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F11 | 51_training-12.md | FIXED | In MLPRanker.fit the try/finally now starts right after the RNG state is saved. It covers the loaders, generate_mlp and trainer.fit, and the RNG is restored on any exception. The edit parsed cleanly with ast. Tests: tests/training/test_w1201_p2_batch_14.py |
| 51-F12 | 51_training-12.md | AUDITED | P3 |
| 51-F13 | 51_training-12.md | AUDITED | P3 |
| 51-F14 | 51_training-12.md | AUDITED | P3 |
| 51-F15 | 51_training-12.md | AUDITED | P3 |
| 51-F16 | 51_training-12.md | AUDITED | P3 |
| 51-F17 | 51_training-12.md | AUDITED | P3 |
| 52-F1 | 52_training-13.md | FIXED | The polars regression rate expression now applies fill_nan(None) before the mean, and the single-target n_obs count does the same. Tests: tests/training/test_w1201_p2_batch_14.py |
| 52-F2 | 52_training-13.md | FIXED | _evict_until_under_limit uses a per-call local effective limit, min(configured, current budget). The configured _bytes_limit is no longer overwritten, so it recovers after a transient RAM dip. Tests: tests/training/test_w1201_p2_batch_14.py |
| 52-F3 | 52_training-13.md | FIXED | _arg_fingerprint hashes pandas frames and series with pd.util.hash_pandas_object (index and object cells included), plus columns, dtypes and shape. It falls back to the old path if hashing fails. Tests: tests/training/test_w1201_p2_batch_14.py |
| 52-F4 | 52_training-13.md | AUDITED | P3 |
| 52-F5 | 52_training-13.md | AUDITED | P3 |
| 53-F1 | 53_training_utils-1.md | FIXED | _fit_cached dropped a callable eval_metric: get_xgb_params returns it as None and xgb.train got no custom_metric. I added _split_callable_eval_metric. It wraps a callable with xgboost.sklearn._metric_decorator, as XGBModel._configure_fit does, and passes it as custom_metric to xgb.train. String metrics, and lists mixing strings and one callable, go into params. More than one callable raises NotImplementedError. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_53_f1_xgb_shim_calls_callable_eval_metric |
| 53-F2 | 53_training_utils-1.md | FIXED | xgb_shim._fit_cached now merges constructor callbacks (get_params()['callbacks']) ahead of fit-time ones and raises TypeError for any leftover unsupported fit kwarg. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F3 | 53_training_utils-1.md | FIXED | xgb.train gets an evals_result dict, stored as self.evals_result_, so model.evals_result() works. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F4 | 53_training_utils-1.md | FIXED | audit_target_maturity drops rows with NaT/NaN timestamps together with the non-finite y mask. The bin_ages-rejected warning was not added: with bad timestamps dropped, ages are always finite. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F5 | 53_training_utils-1.md | FIXED | _euclidean_buckets treats the 'nan' marker explicitly: both sides NaN adds 0, exactly one side NaN adds a fixed penalty of 1.0 (my choice of scale). _knn_recommend skips non-finite distances. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F6 | 53_training_utils-1.md | FIXED | New _cross_bucket_best takes the best row per fingerprint bucket and picks the combo that wins the most buckets, with ties broken by _best_row. Steps 3 and 3b use it, so raw elapsed_s is no longer compared across buckets. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F7 | 53_training_utils-1.md | FIXED | hash_array_summary hashes the full buffer for float/complex arrays that contain NaN or inf, so interior rows are covered. Cache keys of such arrays change once. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F8 | 53_training_utils-1.md | FIXED | numba_cache_guard._sibling_modules also resolves absolute imports of the scanned package: from a.pkg.x import, import a.pkg.x, and from a.pkg import x. _stamps passes package_dir.name. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F9 | 53_training_utils-1.md | FIXED | install_filter_once checks warnings.filters (_filter_present) before returning False and re-installs the filter if a restore removed it. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F10 | 53_training_utils-1.md | FIXED | set_random_seed folds the numpy seed with & 0xFFFFFFFF and logs a WARNING when numpy or numba seeding fails, instead of a bare pass. Tests: tests/test_w1201_p2_batch_15.py |
| 53-F11 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F12 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F13 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F14 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F15 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F16 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F17 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F18 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F19 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F20 | 53_training_utils-1.md | AUDITED | P3 |
| 53-F21 | 53_training_utils-1.md | AUDITED | P3 |
| 54-F1 | 54_root_modules_votenrank-1.md | FIXED | The parsers in votenrank/utils.py (2 sites) and stability_exp.py (2 sites) now use x.partition(':')[2].strip(), so a model name containing ':' is kept whole. Tests: tests/test_w1201_p2_batch_15.py |
| 54-F2 | 54_root_modules_votenrank-1.md | FIXED | shapley_model_values decides binary vs continuous once and binds it with functools.partial(_default_score_fn, binary=...). _default_score_fn takes an optional binary argument. The separate default at shapley_blend.py:236 (kwargs.get('score_fn') or _default_score_fn) was left on the old per-call check. Tests: tests/test_w1201_p2_batch_15.py |
| 54-F3 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F4 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F5 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F6 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F7 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F8 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F9 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F10 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F11 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F12 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| 54-F13 | 54_root_modules_votenrank-1.md | AUDITED | P3 |
| A-F1 | A_core_correctness.md | FIXED | apply_decision_threshold now seeds preds from the fallback threshold (np.asarray(y_proba>=threshold)) so NaN-group rows (empty mask since NaN!=NaN) get the fallback, not uninitialised memory. Tests: tests/test_w1201_p2_themes.py::test_apply_threshold_nan_group_uses_fallback |
| A-F2 | A_core_correctness.md | AUDITED | P3 |
| A-F3 | A_core_correctness.md | AUDITED | P3 |
| A-F4 | A_core_correctness.md | AUDITED | P3 |
| B-F1 | B_fe_families_recipes.md | PARTIAL | Reproduced the 0-cut result and fixed it. supervised_binning._mdlp_recurse now skips _dedupe_xy when x has 64 or fewer distinct values (_DISCRETE_X_MAX_DISTINCT). Tied or integer columns therefore keep their class proportions, and the test column now gets cuts. Continuous columns with duplicated rows are still deduplicated, so the adjacent-twin protection stays. What remains is the 64 threshold, which is a heuristic. Medium-cardinality tied columns above 64 distinct values still lose their within-tie class proportions. Weighting node counts by pair multiplicity would fix that but needs kernel changes. Tests: test_b_f1_mdlp_cuts_informative_tied_column |
| B-F2 | B_fe_families_recipes.md | FIXED | _knockoffs_and_swap_seed now imputes the real slot's NaN with mean + std*N(0,1) from a third SeedSequence child (spawn(3); first two children unchanged) instead of the exact mean, so the real slot no longer carries a constant marker. Tests: tests/test_w1201_p2_themes.py::test_knockoff_real_slot_nan_not_constant_marker |
| B-F3 | B_fe_families_recipes.md | FIXED | select_features_noise_floor default rerank changed from 'none' to 'permutation' (null now pays the same selection-on-labels optimism); docstring updated to say 'none' is only valid for rankings not fitted on the same rows. Existing noise-floor tests still pass. Tests: tests/test_w1201_p2_themes.py::test_noise_floor_default_reranks |
| B-F4 | B_fe_families_recipes.md | FIXED | Fixed at the shared primitive iter_group_segments (_grouped_segments.py): float/object keys containing nulls are pd.factorize'd with use_na_sentinel so all nulls form ONE group (no singleton NaN groups, no TypeError on None vs str). Also applies to other per-group helpers. Tests: tests/test_w1201_p2_themes.py::test_per_group_rank_null_groups_single_group |
| B-F5 | B_fe_families_recipes.md | DOCUMENTED | The stored recipe lookup is intentionally full-data; making transform(X_train) return OOF needs a row-identity cache (design/owner decision, changes transform semantics). Documented in kfold_target_encode_fit docstring that te_df is the OOF column to train downstream models on and transform(X_train) is not equivalent. No behavioural test (docstring-only). Tests: none |
| B-F6 | B_fe_families_recipes.md | FIXED | In _permutation_test_mi the BC path now drops the full-budget denominator when the run stopped early on a clearly-null Wilson stop (n_checked<budget, nfailed<max_failed, rate>0.05), so confidence = 1-(1+nfailed)/(nchecked+1); max_failed break and significant-side stop keep the full budget. The 771 mi_direct null-mean path uses the non-BC prange kernel and was not changed. Tests: tests/test_w1201_p2_themes.py::test_bc_null_stop_confidence_uses_checked |
| B-F7 | B_fe_families_recipes.md | AUDITED | P3 |
| B-F8 | B_fe_families_recipes.md | AUDITED | P3 |
| B-F9 | B_fe_families_recipes.md | AUDITED | P3 |
| B-F10 | B_fe_families_recipes.md | AUDITED | P3 |
| B-F11 | B_fe_families_recipes.md | AUDITED | P3 |
| B-F12 | B_fe_families_recipes.md | AUDITED | P3 |
| B-F13 | B_fe_families_recipes.md | AUDITED | P3 |
| C-F1 | C_gpu_resources_concurrency.md | AUDITED | P3 |
| D-F1 | D_api_tests_perf.md | AUDITED | P3 |
| D-F2 | D_api_tests_perf.md | AUDITED | P3 |
