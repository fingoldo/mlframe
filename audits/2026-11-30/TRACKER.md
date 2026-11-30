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
| 01-F1 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F2 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F3 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F4 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F5 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F6 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F7 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F8 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F9 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F10 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F11 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F12 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F13 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F14 | 01_root_modules_etc-1.md | AUDITED | P2 |
| 01-F15 | 01_root_modules_etc-1.md | AUDITED | P2 |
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
| 02-F3 | 02_competition_etc-1.md | AUDITED | P2 |
| 02-F4 | 02_competition_etc-1.md | AUDITED | P2 |
| 02-F5 | 02_competition_etc-1.md | AUDITED | P2 |
| 02-F6 | 02_competition_etc-1.md | AUDITED | P2 |
| 02-F7 | 02_competition_etc-1.md | AUDITED | P2 |
| 02-F8 | 02_competition_etc-1.md | AUDITED | P2 |
| 02-F9 | 02_competition_etc-1.md | AUDITED | P2 |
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
| 03-F4 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F5 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F6 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F7 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F8 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F9 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F10 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F11 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F12 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F13 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F14 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F15 | 03_data_valuation_etc-1.md | AUDITED | P2 |
| 03-F16 | 03_data_valuation_etc-1.md | AUDITED | P2 |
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
| 04-F3 | 04_feature_engineering-1.md | AUDITED | P2 |
| 04-F4 | 04_feature_engineering-1.md | AUDITED | P2 |
| 04-F5 | 04_feature_engineering-1.md | AUDITED | P2 |
| 04-F6 | 04_feature_engineering-1.md | AUDITED | P2 |
| 04-F7 | 04_feature_engineering-1.md | AUDITED | P2 |
| 04-F8 | 04_feature_engineering-1.md | AUDITED | P2 |
| 04-F9 | 04_feature_engineering-1.md | AUDITED | P2 |
| 04-F10 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F11 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F12 | 04_feature_engineering-1.md | AUDITED | P3 |
| 04-F13 | 04_feature_engineering-1.md | AUDITED | P2 |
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
| 05-F3 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F4 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F5 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F6 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F7 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F8 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F9 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F10 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F11 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F12 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F13 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F14 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F15 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F16 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F17 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F18 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F19 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F20 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F21 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F22 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F23 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F24 | 05_feature_engineering-2.md | AUDITED | P2 |
| 05-F25 | 05_feature_engineering-2.md | AUDITED | P2 |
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
| 06-F4 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F5 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F6 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F7 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F8 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F9 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F10 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F11 | 06_feature_engineering-3.md | AUDITED | P2 |
| 06-F12 | 06_feature_engineering-3.md | AUDITED | P2 |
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
| 07-F2 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F3 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F4 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F5 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F6 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F7 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F8 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F9 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F10 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F11 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F12 | 07_feature_engineering-4.md | AUDITED | P2 |
| 07-F13 | 07_feature_engineering-4.md | AUDITED | P2 |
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
| 10-F3 | 10_feature_selection-3.md | AUDITED | P2 |
| 10-F4 | 10_feature_selection-3.md | AUDITED | P2 |
| 10-F5 | 10_feature_selection-3.md | AUDITED | P2 |
| 10-F6 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F7 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F8 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F9 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F10 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F11 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F12 | 10_feature_selection-3.md | AUDITED | P3 |
| 10-F13 | 10_feature_selection-3.md | AUDITED | P3 |
| 11-F1 | 11_feature_selection-4.md | AUDITED | P3 |
| 12-F1 | 12_feature_selection-5.md | AUDITED | P2 |
| 12-F2 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F3 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F4 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F5 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F6 | 12_feature_selection-5.md | AUDITED | P3 |
| 12-F7 | 12_feature_selection-5.md | AUDITED | P3 |
| 13-F1 | 13_feature_selection-6.md | FIXED | In _probe_signals, np_ratio is now computed from the original n and p before the probe row cap. Only the RF probe uses the capped rows. Tests: test_13_f1_np_ratio_uses_original_rows |
| 13-F2 | 13_feature_selection-6.md | AUDITED | P2 |
| 13-F3 | 13_feature_selection-6.md | AUDITED | P2 |
| 13-F4 | 13_feature_selection-6.md | AUDITED | P2 |
| 13-F5 | 13_feature_selection-6.md | AUDITED | P2 |
| 13-F6 | 13_feature_selection-6.md | AUDITED | P2 |
| 13-F7 | 13_feature_selection-6.md | AUDITED | P2 |
| 13-F8 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F9 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F10 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F11 | 13_feature_selection-6.md | AUDITED | P3 |
| 13-F12 | 13_feature_selection-6.md | AUDITED | P3 |
| 14-F1 | 14_feature_selection-7.md | FIXED | _stage_select_survivors now stores a plug-in copy of the II array (st.ii_arr_plugin) before the Miller-Madow re-rank. _stage_confirm_pairs passes that copy to the permutation confirmation, so the observation and the plug-in null are on the same scale. The MM and anti-redundancy values are still used for ranking and the floor. Tests: test_14_f1_confirmation_gets_plugin_ii (a stage-level test with patched helpers, not a full run of the cat-FE step) |
| 14-F2 | 14_feature_selection-7.md | AUDITED | P2 |
| 14-F3 | 14_feature_selection-7.md | AUDITED | P2 |
| 14-F4 | 14_feature_selection-7.md | AUDITED | P2 |
| 14-F5 | 14_feature_selection-7.md | AUDITED | P3 |
| 14-F6 | 14_feature_selection-7.md | AUDITED | P2 |
| 14-F7 | 14_feature_selection-7.md | AUDITED | P2 |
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
| 15-F2 | 15_feature_selection-8.md | AUDITED | P2 |
| 15-F3 | 15_feature_selection-8.md | AUDITED | P2 |
| 15-F4 | 15_feature_selection-8.md | AUDITED | P2 |
| 15-F5 | 15_feature_selection-8.md | AUDITED | P2 |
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
| 17-F1 | 17_feature_selection-10.md | AUDITED | P2 |
| 17-F2 | 17_feature_selection-10.md | AUDITED | P3 |
| 17-F3 | 17_feature_selection-10.md | AUDITED | P2 |
| 17-F4 | 17_feature_selection-10.md | AUDITED | P3 |
| 18-F1 | 18_feature_selection-11.md | AUDITED | P2 |
| 18-F2 | 18_feature_selection-11.md | AUDITED | P3 |
| 18-F3 | 18_feature_selection-11.md | AUDITED | P3 |
| 18-F4 | 18_feature_selection-11.md | AUDITED | P3 |
| 19-F1 | 19_feature_selection-12.md | AUDITED | P2 |
| 19-F2 | 19_feature_selection-12.md | AUDITED | P2 |
| 19-F3 | 19_feature_selection-12.md | AUDITED | P3 |
| 19-F4 | 19_feature_selection-12.md | AUDITED | P3 |
| 19-F5 | 19_feature_selection-12.md | AUDITED | P3 |
| 19-F6 | 19_feature_selection-12.md | AUDITED | P3 |
| 20-F1 | 20_feature_selection-13.md | AUDITED | P2 |
| 20-F2 | 20_feature_selection-13.md | AUDITED | P3 |
| 21-F1 | 21_feature_selection-14.md | AUDITED | P3 |
| 22-F1 | 22_feature_selection-15.md | AUDITED | P2 |
| 22-F2 | 22_feature_selection-15.md | AUDITED | P2 |
| 22-F3 | 22_feature_selection-15.md | AUDITED | P2 |
| 22-F4 | 22_feature_selection-15.md | AUDITED | P2 |
| 22-F5 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F6 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F7 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F8 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F9 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F10 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F11 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F12 | 22_feature_selection-15.md | AUDITED | P3 |
| 22-F13 | 22_feature_selection-15.md | AUDITED | P3 |
| 23-F1 | 23_feature_selection-16.md | AUDITED | P2 |
| 23-F2 | 23_feature_selection-16.md | AUDITED | P2 |
| 23-F3 | 23_feature_selection-16.md | AUDITED | P3 |
| 24-F1 | 24_feature_selection-17.md | AUDITED | P2 |
| 24-F2 | 24_feature_selection-17.md | AUDITED | P2 |
| 24-F3 | 24_feature_selection-17.md | AUDITED | P3 |
| 24-F4 | 24_feature_selection-17.md | AUDITED | P3 |
| 24-F5 | 24_feature_selection-17.md | AUDITED | P3 |
| 24-F6 | 24_feature_selection-17.md | AUDITED | P3 |
| 25-F1 | 25_feature_selection-18.md | AUDITED | P2 |
| 25-F2 | 25_feature_selection-18.md | AUDITED | P3 |
| 25-F3 | 25_feature_selection-18.md | AUDITED | P3 |
| 26-F1 | 26_feature_selection-19.md | AUDITED | P3 |
| 27-F1 | 27_feature_selection-20.md | AUDITED | P2 |
| 27-F2 | 27_feature_selection-20.md | AUDITED | P2 |
| 27-F3 | 27_feature_selection-20.md | AUDITED | P2 |
| 27-F4 | 27_feature_selection-20.md | AUDITED | P2 |
| 27-F5 | 27_feature_selection-20.md | AUDITED | P3 |
| 27-F6 | 27_feature_selection-20.md | AUDITED | P3 |
| 27-F7 | 27_feature_selection-20.md | AUDITED | P3 |
| 27-F8 | 27_feature_selection-20.md | AUDITED | P3 |
| 28-F1 | 28_feature_selection-21.md | FIXED | _cheapest_pair and _merge_levels in _categorical_target_fold.py are now @njit(cache=True, nogil=True). The first-in-row-major tie order is unchanged. _agglomerate itself stays plain Python, but its O(k^3) inner loops now run compiled. I did not time a 500-level column. Tests: test_28_f1_agglomerate_helpers_are_jitted |
| 28-F2 | 28_feature_selection-21.md | AUDITED | P2 |
| 28-F3 | 28_feature_selection-21.md | AUDITED | P2 |
| 28-F4 | 28_feature_selection-21.md | AUDITED | P3 |
| 28-F5 | 28_feature_selection-21.md | AUDITED | P3 |
| 29-F1 | 29_feature_selection-22.md | AUDITED | P3 |
| 29-F2 | 29_feature_selection-22.md | AUDITED | P3 |
| 30-F1 | 30_feature_selection-23.md | AUDITED | P2 |
| 30-F2 | 30_feature_selection-23.md | AUDITED | P3 |
| 30-F3 | 30_feature_selection-23.md | AUDITED | P3 |
| 30-F4 | 30_feature_selection-23.md | AUDITED | P3 |
| 31-F1 | 31_feature_selection-24.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Already fixed: _impute_runs in aggregate_importances_dispatched leaves signed tables unimputed (NaN dropped), not 'worst'-filled. Guard test added. Tests: tests/feature_selection/wrappers/test_w1130_rfecv_wrappers.py |
| 31-F2 | 31_feature_selection-24.md | AUDITED | P2 |
| 31-F3 | 31_feature_selection-24.md | AUDITED | P2 |
| 31-F4 | 31_feature_selection-24.md | AUDITED | P2 |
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
| 32-F6 | 32_feature_selection-25.md | AUDITED | P2 |
| 32-F7 | 32_feature_selection-25.md | AUDITED | P2 |
| 32-F8 | 32_feature_selection-25.md | AUDITED | P2 |
| 32-F9 | 32_feature_selection-25.md | AUDITED | P2 |
| 32-F10 | 32_feature_selection-25.md | AUDITED | P2 |
| 32-F11 | 32_feature_selection-25.md | AUDITED | P2 |
| 32-F12 | 32_feature_selection-25.md | AUDITED | P2 |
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
| 33-F2 | 33_inference_etc-1.md | AUDITED | P2 |
| 33-F3 | 33_inference_etc-1.md | AUDITED | P2 |
| 33-F4 | 33_inference_etc-1.md | AUDITED | P2 |
| 33-F5 | 33_inference_etc-1.md | AUDITED | P2 |
| 33-F6 | 33_inference_etc-1.md | AUDITED | P2 |
| 33-F7 | 33_inference_etc-1.md | AUDITED | P3 |
| 33-F8 | 33_inference_etc-1.md | AUDITED | P3 |
| 33-F9 | 33_inference_etc-1.md | AUDITED | P3 |
| 34-F1 | 34_metrics-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _fast_mae_seq already carries @numba.njit(**NUMBA_NJIT_PARAMS). Tests: tests/test_w1130_misc_packages.py |
| 34-F2 | 34_metrics-1.md | AUDITED | P2 |
| 34-F3 | 34_metrics-1.md | AUDITED | P2 |
| 34-F4 | 34_metrics-1.md | AUDITED | P2 |
| 34-F5 | 34_metrics-1.md | AUDITED | P2 |
| 34-F6 | 34_metrics-1.md | AUDITED | P2 |
| 34-F7 | 34_metrics-1.md | AUDITED | P2 |
| 34-F8 | 34_metrics-1.md | AUDITED | P2 |
| 34-F9 | 34_metrics-1.md | AUDITED | P3 |
| 34-F10 | 34_metrics-1.md | AUDITED | P3 |
| 34-F11 | 34_metrics-1.md | AUDITED | P3 |
| 34-F12 | 34_metrics-1.md | AUDITED | P3 |
| 34-F13 | 34_metrics-1.md | AUDITED | P3 |
| 34-F14 | 34_metrics-1.md | AUDITED | P3 |
| 35-F1 | 35_models-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _apply_diversity_and_flavour_filters already calls realign_gate_preds(_pre_div_members, gate.members, gate.gate_preds) after apply_diversity_drop. I did not narrow the blanket except in run_stacking_aware_gate (it is marked defensive). Tests: tests/test_w1130_misc_packages.py |
| 35-F2 | 35_models-1.md | AUDITED | P2 |
| 35-F3 | 35_models-1.md | AUDITED | P2 |
| 35-F4 | 35_models-1.md | AUDITED | P2 |
| 35-F5 | 35_models-1.md | AUDITED | P2 |
| 35-F6 | 35_models-1.md | AUDITED | P2 |
| 35-F7 | 35_models-1.md | AUDITED | P2 |
| 35-F8 | 35_models-1.md | AUDITED | P2 |
| 35-F9 | 35_models-1.md | AUDITED | P2 |
| 35-F10 | 35_models-1.md | AUDITED | P2 |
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
| 36-F2 | 36_preprocessing-1.md | AUDITED | P2 |
| 36-F3 | 36_preprocessing-1.md | AUDITED | P2 |
| 36-F4 | 36_preprocessing-1.md | AUDITED | P2 |
| 36-F5 | 36_preprocessing-1.md | AUDITED | P2 |
| 36-F6 | 36_preprocessing-1.md | AUDITED | P2 |
| 36-F7 | 36_preprocessing-1.md | AUDITED | P2 |
| 36-F8 | 36_preprocessing-1.md | AUDITED | P2 |
| 36-F9 | 36_preprocessing-1.md | AUDITED | P2 |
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
| 37-F2 | 37_reporting-1.md | AUDITED | P2 |
| 37-F3 | 37_reporting-1.md | AUDITED | P2 |
| 37-F4 | 37_reporting-1.md | AUDITED | P2 |
| 37-F5 | 37_reporting-1.md | AUDITED | P2 |
| 37-F6 | 37_reporting-1.md | AUDITED | P3 |
| 37-F7 | 37_reporting-1.md | AUDITED | P3 |
| 37-F8 | 37_reporting-1.md | AUDITED | P3 |
| 37-F9 | 37_reporting-1.md | AUDITED | P3 |
| 38-F1 | 38_reporting-2.md | AUDITED | P2 |
| 38-F2 | 38_reporting-2.md | AUDITED | P2 |
| 38-F3 | 38_reporting-2.md | AUDITED | P2 |
| 38-F4 | 38_reporting-2.md | AUDITED | P2 |
| 38-F5 | 38_reporting-2.md | AUDITED | P2 |
| 38-F6 | 38_reporting-2.md | AUDITED | P2 |
| 38-F7 | 38_reporting-2.md | AUDITED | P2 |
| 38-F8 | 38_reporting-2.md | AUDITED | P2 |
| 38-F9 | 38_reporting-2.md | AUDITED | P2 |
| 38-F10 | 38_reporting-2.md | AUDITED | P2 |
| 38-F11 | 38_reporting-2.md | AUDITED | P2 |
| 38-F12 | 38_reporting-2.md | AUDITED | P2 |
| 38-F13 | 38_reporting-2.md | AUDITED | P2 |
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
| 39-F1 | 39_reporting_etc-1.md | AUDITED | P2 |
| 39-F2 | 39_reporting_etc-1.md | AUDITED | P2 |
| 39-F3 | 39_reporting_etc-1.md | AUDITED | P2 |
| 39-F4 | 39_reporting_etc-1.md | AUDITED | P2 |
| 39-F5 | 39_reporting_etc-1.md | AUDITED | P2 |
| 39-F6 | 39_reporting_etc-1.md | AUDITED | P2 |
| 39-F7 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F8 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F9 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F10 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F11 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F12 | 39_reporting_etc-1.md | AUDITED | P3 |
| 39-F13 | 39_reporting_etc-1.md | AUDITED | P3 |
| 40-F1 | 40_training-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). decision_threshold_block already reduces a 2-D oof_probs to the positive column (shape[1]==2) and skips multiclass before ravel. Test fixed to pass model_entry=None, the required positional arg it omitted. Tests: tests/training/test_w1130_training_core.py |
| 40-F2 | 40_training-1.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). Both LGB _signature_of and XGB _signature_of already use compute_signature(exact_numeric=True). The existing test confirms a single edited unsampled cell changes the key. Tests: tests/training/test_w1130_training_core.py |
| 40-F3 | 40_training-1.md | AUDITED | P2 |
| 40-F4 | 40_training-1.md | AUDITED | P2 |
| 40-F5 | 40_training-1.md | AUDITED | P2 |
| 40-F6 | 40_training-1.md | AUDITED | P2 |
| 40-F7 | 40_training-1.md | AUDITED | P2 |
| 40-F8 | 40_training-1.md | AUDITED | P2 |
| 40-F9 | 40_training-1.md | AUDITED | P2 |
| 40-F10 | 40_training-1.md | AUDITED | P2 |
| 40-F11 | 40_training-1.md | AUDITED | P2 |
| 40-F12 | 40_training-1.md | AUDITED | P2 |
| 40-F13 | 40_training-1.md | AUDITED | P3 |
| 40-F14 | 40_training-1.md | AUDITED | P3 |
| 40-F15 | 40_training-1.md | AUDITED | P3 |
| 40-F16 | 40_training-1.md | AUDITED | P3 |
| 40-F17 | 40_training-1.md | AUDITED | P3 |
| 40-F18 | 40_training-1.md | AUDITED | P3 |
| 40-F19 | 40_training-1.md | AUDITED | P3 |
| 40-F20 | 40_training-1.md | AUDITED | P3 |
| 40-F21 | 40_training-1.md | AUDITED | P3 |
| 41-F1 | 41_training-2.md | AUDITED | P2 |
| 41-F2 | 41_training-2.md | AUDITED | P3 |
| 41-F3 | 41_training-2.md | AUDITED | P3 |
| 41-F4 | 41_training-2.md | AUDITED | P3 |
| 42-F1 | 42_training-3.md | AUDITED | P2 |
| 43-F1 | 43_training-4.md | AUDITED | P3 |
| 43-F2 | 43_training-4.md | AUDITED | P3 |
| 43-F3 | 43_training-4.md | AUDITED | P3 |
| 44-F1 | 44_training-5.md | AUDITED | P2 |
| 44-F2 | 44_training-5.md | AUDITED | P3 |
| 45-F1 | 45_training-6.md | AUDITED | P3 |
| 46-F1 | 46_training-7.md | AUDITED | P2 |
| 46-F2 | 46_training-7.md | AUDITED | P2 |
| 46-F3 | 46_training-7.md | AUDITED | P2 |
| 46-F4 | 46_training-7.md | AUDITED | P2 |
| 46-F5 | 46_training-7.md | AUDITED | P3 |
| 46-F6 | 46_training-7.md | AUDITED | P3 |
| 47-F1 | 47_training-8.md | AUDITED | P2 |
| 47-F2 | 47_training-8.md | AUDITED | P2 |
| 47-F3 | 47_training-8.md | AUDITED | P2 |
| 47-F4 | 47_training-8.md | AUDITED | P2 |
| 47-F5 | 47_training-8.md | AUDITED | P2 |
| 47-F6 | 47_training-8.md | AUDITED | P3 |
| 47-F7 | 47_training-8.md | AUDITED | P3 |
| 47-F8 | 47_training-8.md | AUDITED | P3 |
| 47-F9 | 47_training-8.md | AUDITED | P3 |
| 47-F10 | 47_training-8.md | AUDITED | P3 |
| 47-F11 | 47_training-8.md | AUDITED | P3 |
| 48-F1 | 48_training-9.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). resolve_ctx_sample_weight (core/_ctx_sample_weight.py) already selects the first non-uniform schema's weights, and the ensembling and recurrent phases use it. The existing test passes. Tests: tests/training/test_w1130_training_core.py |
| 48-F2 | 48_training-9.md | FIXED | Fixed in this pass (verified by the fix agents against the working tree). _predict_mlframe_mo_len_all_probs already delegates to _apply_suite_ensemble, which holds the multi-target guard. The existing test passes. Tests: tests/training/test_w1130_training_core.py |
| 48-F3 | 48_training-9.md | AUDITED | P2 |
| 48-F4 | 48_training-9.md | AUDITED | P2 |
| 48-F5 | 48_training-9.md | AUDITED | P2 |
| 48-F6 | 48_training-9.md | AUDITED | P2 |
| 48-F7 | 48_training-9.md | AUDITED | P2 |
| 48-F8 | 48_training-9.md | AUDITED | P2 |
| 48-F9 | 48_training-9.md | AUDITED | P3 |
| 48-F10 | 48_training-9.md | AUDITED | P3 |
| 48-F11 | 48_training-9.md | AUDITED | P3 |
| 48-F12 | 48_training-9.md | AUDITED | P3 |
| 49-F1 | 49_training-10.md | AUDITED | P2 |
| 49-F2 | 49_training-10.md | AUDITED | P3 |
| 50-F1 | 50_training-11.md | AUDITED | P3 |
| 50-F2 | 50_training-11.md | AUDITED | P3 |
| 51-F1 | 51_training-12.md | FIXED | The polars row-wise-summary fastpath never filled out_row_wise_replay["columns"], and it chose columns by dtype.is_numeric() only. That excluded Boolean columns and kept all-null train columns, unlike the pandas path. It now takes numeric plus Boolean columns, drops columns that are all-null on train, casts bools to Int8 for the stats call, and writes the pinned list into out_row_wise_replay. apply_preprocessing_extensions passes the replay dict through to the fastpath. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_51_f1_polars_fastpath_pins_columns_bool_promoted_allnull_dropped |
| 51-F2 | 51_training-12.md | FIXED | Reproduced for entity_time. The target-encoding and latent-SVD steps share the same unguarded idx.max() on an empty index, and cross-sectional raises ValueError on the schema-less empty frame, so I fixed all four. An empty split (row_count==0) is now returned unchanged: entity_time loop, target-encoding _lookup_split, latent-SVD _slice and _join_embeddings, and the cross-sectional split loop (which now imports row_count). Train still gets its new columns. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_51_f2_entity_time_empty_val_split, test_51_f2_target_encoding_empty_val_split, test_51_f2_latent_svd_empty_val_split, test_51_f2_cross_sectional_empty_val_split |
| 51-F3 | 51_training-12.md | AUDITED | P2 |
| 51-F4 | 51_training-12.md | AUDITED | P2 |
| 51-F5 | 51_training-12.md | AUDITED | P2 |
| 51-F6 | 51_training-12.md | AUDITED | P2 |
| 51-F7 | 51_training-12.md | AUDITED | P2 |
| 51-F8 | 51_training-12.md | AUDITED | P2 |
| 51-F9 | 51_training-12.md | AUDITED | P2 |
| 51-F10 | 51_training-12.md | AUDITED | P2 |
| 51-F11 | 51_training-12.md | AUDITED | P2 |
| 51-F12 | 51_training-12.md | AUDITED | P3 |
| 51-F13 | 51_training-12.md | AUDITED | P3 |
| 51-F14 | 51_training-12.md | AUDITED | P3 |
| 51-F15 | 51_training-12.md | AUDITED | P3 |
| 51-F16 | 51_training-12.md | AUDITED | P3 |
| 51-F17 | 51_training-12.md | AUDITED | P3 |
| 52-F1 | 52_training-13.md | AUDITED | P2 |
| 52-F2 | 52_training-13.md | AUDITED | P2 |
| 52-F3 | 52_training-13.md | AUDITED | P2 |
| 52-F4 | 52_training-13.md | AUDITED | P3 |
| 52-F5 | 52_training-13.md | AUDITED | P3 |
| 53-F1 | 53_training_utils-1.md | FIXED | _fit_cached dropped a callable eval_metric: get_xgb_params returns it as None and xgb.train got no custom_metric. I added _split_callable_eval_metric. It wraps a callable with xgboost.sklearn._metric_decorator, as XGBModel._configure_fit does, and passes it as custom_metric to xgb.train. String metrics, and lists mixing strings and one callable, go into params. More than one callable raises NotImplementedError. Tests: tests/training/pipeline/test_w1130_training_pipeline_xgb.py::test_53_f1_xgb_shim_calls_callable_eval_metric |
| 53-F2 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F3 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F4 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F5 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F6 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F7 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F8 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F9 | 53_training_utils-1.md | AUDITED | P2 |
| 53-F10 | 53_training_utils-1.md | AUDITED | P2 |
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
| 54-F1 | 54_root_modules_votenrank-1.md | AUDITED | P2 |
| 54-F2 | 54_root_modules_votenrank-1.md | AUDITED | P2 |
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
| A-F1 | A_core_correctness.md | AUDITED | P2 |
| A-F2 | A_core_correctness.md | AUDITED | P3 |
| A-F3 | A_core_correctness.md | AUDITED | P3 |
| A-F4 | A_core_correctness.md | AUDITED | P3 |
| B-F1 | B_fe_families_recipes.md | PARTIAL | Reproduced the 0-cut result and fixed it. supervised_binning._mdlp_recurse now skips _dedupe_xy when x has 64 or fewer distinct values (_DISCRETE_X_MAX_DISTINCT). Tied or integer columns therefore keep their class proportions, and the test column now gets cuts. Continuous columns with duplicated rows are still deduplicated, so the adjacent-twin protection stays. What remains is the 64 threshold, which is a heuristic. Medium-cardinality tied columns above 64 distinct values still lose their within-tie class proportions. Weighting node counts by pair multiplicity would fix that but needs kernel changes. Tests: test_b_f1_mdlp_cuts_informative_tied_column |
| B-F2 | B_fe_families_recipes.md | AUDITED | P2 |
| B-F3 | B_fe_families_recipes.md | AUDITED | P2 |
| B-F4 | B_fe_families_recipes.md | AUDITED | P2 |
| B-F5 | B_fe_families_recipes.md | AUDITED | P2 |
| B-F6 | B_fe_families_recipes.md | AUDITED | P2 |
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
