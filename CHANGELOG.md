# Changelog

All notable user-facing changes to **mlframe** are documented here, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format; the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Engineering detail (performance work, kernels, refactors, tests, CI) lives in the git history.

## [Unreleased]

### Added

- `mlframe.feature_engineering.text`: length, punctuation and entropy features, 17 readability scores counted in one pass over the text (4 times faster than `textstat`, same values), sentiment, and similarities of sentence embeddings; `add_text_features` adds them to a polars frame. Install with `mlframe[text]`.

### Fixed

- Tied values get the same rank in the tail-concentration check, the interaction prerank and the engineered-separability panels; position used to break the tie.
- Boosting-leaf and random-feature out-of-fold columns are NaN (no leaf) on rows no fold validated, not uninitialised memory or zeros.
- **Breaking:** `MLPRanker` takes `n_estimators` and `random_state` only; the `n_epochs` and `seed` aliases are removed.
- Two places where threads could enter numba `parallel=True` kernels at once, which aborts the process on the `workqueue` threading layer: the bootstrap scorer pool and the discretisation warm-up (the warm-up now runs only on TBB).

### Behaviour change

- `MRMR.fe_rejection_ledger_` lists, for each pair-screen gate, reason and step, only the 1000 rejected pairs nearest to their threshold, plus a `pair_rejections_unlisted` row with how many it left out; every pair is counted in the new `fe_pair_rejection_counts_`. Other rejections are listed in full as before. `fe_rejection_ledger_pair_rows=None` lists every pair.
- MRMR `fe_sufficient_summary_ridge_alpha` defaults to `1e-6`, so the feature-engineering early stop fires once the selection already explains the target.
- **Breaking:** `MRMR(nbins_strategy=...)`, `nbins_strategy_kwargs` and `MLFRAME_QS_MAX_BINS` are removed with no alias; old names raise `ValueError`. What to do: use `binning_scheme`, `nbins_rule` and `nbins_cap`.
- **Breaking:** `BorutaShap` results and history exist only under trailing-underscore names (`accepted_`, `rejected_`, `tentative_`, `history_x_`, ...). What to do: rename attribute access; old pickles still load.
- **Breaking:** every training config is strict (`BaseConfig` is `extra="forbid"`), closed sets are `Literal`s, and the `*_kwargs` / `mlp_kwargs` dicts are validated: bad fields or values raise at construction.
- **Breaking:** `FeatureSelectionConfig` takes one strict sub-config per selector (e.g. `mrmr=MRMRConfig(...)`); `use_X_fs` flags, `X_kwargs` dicts and flat `rfecv_*` / `mrmr_*` / `pre_screen_*` fields are gone, and old pickled configs do not load.
- **Breaking:** `SimpleFeaturesAndTargetsExtractor` threshold dicts are `classification_gt/lt/gte/lte_thresholds`, producing `..._gt_N` / `..._gte_N` columns. What to do: replace `classification_lower/upper_thresholds` (old names raise `TypeError`).
- `"target"` categorical encoding is no longer accepted by `PreprocessingBackendConfig.categorical_encoding`.
- Metadata of trained models is keyed by a unique `model_name` (e.g. `cb_recency`, `EnsARITHM [cb+xgb+lgb]`) instead of the class name or list index.
- Targets with missing labels train on their labelled rows by default (`TrainingBehaviorConfig.target_null_policy="drop_rows"`; `"raise"` refuses them as before); a target containing +-inf is always refused.
- Every MRMR feature-engineering stage of a step reads only that step's input features; engineered-on-engineered columns produced by stage chaining are gone.
- `target_transform_search` is on by default: continuous targets get an inverse-link search, with the verdict logged at INFO; pass `False` to disable.
- Corrective defaults are on: `HybridSelector(fit_on_train_only=True)`, `null_floor_mult=2.5`, `nested_tau_null=True`, `scan_on_train_rows=True`, `mise_rescale=True`; pass `False` for the previous behaviour.
- The `quantile` binning scheme defaults to the `sturges` bin count instead of `rice_capped`; `nbins_rule='rice_capped'` stays selectable.
- MRMR defaults: `fe_mm_debias_prevalence=True`; `fe_hybrid_orth_auto_scorer_enable` and `fe_hybrid_orth_ensemble_enable` are `False` again.
- `fe_stability_vote_enable`, `fe_escalation_underdelivery_enable` and `fe_pair_prewarp_enable` default to `None` (auto, resolves on), so an explicit `True` is honoured under `fe_fast_search=True`.
- `fe_pair_usability_prescan_max_pairs` and `fe_binned_numeric_agg_max_pairs` default to `None` (score every pair); integer caps are still accepted.
- The unary and interaction credit tests use at most 10000 rows by default (`MLFRAME_FE_CREDIT_MAX_ROWS`, `=0` uses all rows).
- While an `MRMR` fit runs, the Python heap that existed before it is frozen (`gc.freeze`) and the generation-0 GC threshold is raised; both are restored when the last concurrent fit ends. A caller's own freeze or a disabled collector is left alone; `MLFRAME_FIT_GC_FREEZE=0` turns this off.
- Rank binning keeps a run of tied values in one bin; scores of tied columns change and the CPU and GPU paths agree.
- `select_features_noise_floor` defaults to `stop_rule="band"`; `stop_rule="plateau"` restores the previous rule.
- MDLP on a continuous target (`mdlp`, `mdlp_validated`) uses 16 pseudo-classes and 15 permutation shuffles; `y_pseudo_classes=64` and `mdlp_n_permutations` restore the old search.
- A fit no longer starts kernel-tuning sweeps in the background. What to do: run `mlframe-tune-kernels ensure` once after installing or upgrading; `MLFRAME_AUTOTUNE=on` restores the old behaviour.
- MRMR GPU-resident FE (`MLFRAME_FE_GPU_STRICT`) engages automatically from `MLFRAME_FE_GPU_STRICT_AUTO_MIN_N` (100000) rows on a usable CUDA device; `=0` pins the CPU path, `=1` forces it.
- RFECV `one_se_max` / `one_se_min` (and `n_features_selection_rule="auto"`) use a true standard-error band; `one_se_max_foldstd` / `one_se_min_foldstd` keep the legacy band.
- Feature selectors with an internal CV or hold-out follow one temporal/grouped/i.i.d. policy (`FeatureSelectionConfig.unified_cv_policy=True`); `TrainingBehaviorConfig.oof_has_time` defaults to `None`.
- Train rows are ordered chronologically at split time (`TrainingSplitConfig.chronological_train_order=True`), and CatBoost then gets `has_time=True` under a temporal policy unless set explicitly.
- `ShapProxiedFS` SU clustering is chance-corrected by default (`cluster_su_chance_correction=True`); `False` restores the raw scan.
- `train_mlframe_models_suite` also trains a `HurdleRegressor` for zero-inflated regression targets (`TrainingBehaviorConfig.hurdle_for_zero_inflated`, default on).
- Report artifacts are rendered in the background (`ReportingConfig.async_render="auto"`; `False` opts out); `adversarial_fold_selection` is opt-in in `OutputConfig.run_diagnostics`.
- The five slowest per-model diagnostics (`pdp_ice`, `shap_panels`, `slice_finder`, `model_card`, `risk_coverage_charts`) are opt-in; set them to `True` on `ReportingConfig`.
- Composite specs whose honest-holdout RMSE gain is at most `min_honest_gain_to_train` (default 0.001) are no longer trained.
- Composite log/cbrt/Yeo-Johnson/Box-Cox/signed-power targets predict the conditional mean via a smearing correction; set `estimator.smearing = False` before `fit` to opt out.
- Composite-discovery cache keys (`data_signature`) no longer depend on library versions; existing cache entries miss once.
- `HybridSelector.transform` raises `ValueError` when a selected feature cannot be produced, instead of silently returning fewer columns.
- Boosters switch to CPU while the GPU is busy with other work (`MLFRAME_GPU_BUSY_UTIL_PCT`, default 70); `MLFRAME_GPU_CONTENTION_CPU_FALLBACK=0` turns this off.

### Added

- MRMR `fe_unary_credit_enable` turns the unary-transform and interaction credit off per estimator; `MLFRAME_FE_UNARY_CREDIT=0` still works process-wide.
- Unary-transform credit (default on): a selected column's credited form (`sin(x1)`, `log(x1)`, ...) is appended as a replayable `unary_credit` recipe; `MLFRAME_FE_UNARY_CREDIT=0` turns it off.
- Interaction credit for regression: products of unary forms become `unary_credit_product` recipes (`mul(sin(x1),log(x2))`); `MRMR.unary_forms_` and `unary_forms_tied_` report detected forms.
- Credit parsimony removes columns a credited form makes redundant; `MLFRAME_FE_CREDIT_PARSIMONY=0` turns it off.
- `target_transform_` holds the target-link verdict: name, params, statistics, reason and the fitted `transform` (forward and clipped inverse).
- Offset-product FE for interactions whose factor changes sign inside the data range (`fe_offset_product_enable`, default on; recipe `offset_product`).
- Out-of-fold warp of non-monotone numeric columns (`fe_oof_warp_enable`, default on; recipe `oof_warp1d`).
- Row statistics over a learned subset of columns (`fe_row_stat_enable`, default on; recipe `row_stat`).
- Pair interaction screen and 2-D cell table for the linear list (`fe_oof_cell2d_enable`, default on, with `usability_aware_lists=True`; recipe `oof_cell2d`).
- MRMR residual rescue for regression (`fe_residual_rescue_enable`, default on; `fe_residual_rescue_min_relative_gain`, `fe_residual_rescue_max_admit`).
- Binned numeric aggregation keeps a column the CMI gate rejects when it lifts an out-of-fold linear fit (default on).
- Triplet FE appends a joint cell table `cell3(a,b,c)` over few-level columns; compaction can replace features sharing three operands by a `cat_triple_cross` table.
- `fe_keep_linearly_usable_raw_operands` (default follows `use_simple_mode`) keeps raw operands that a lossy composite would subsume.
- `HybridSelector(twin_corr=...)` (opt-in) drops a kept near-twin column that adds nothing to a held-out fit.
- `MRMR(screen_fdr_null_permutations=...)` sets the screen's permutation-null shuffles (default 999; 0 disables the floor).
- `MRMR._get_required_original_feature_names()` lists the input columns `transform` reads, so predict-time code can load only those.
- `MRMR.fe_execution_log_` and `MRMR.get_fe_execution_log()` record every timed fit stage (`MLFRAME_EXEC_LOG=0` off); `fit_residency_` reports the fit's host/device plan (`MLFRAME_FIT_RESIDENT`).
- `fe_provenance_` gains `in_output`, `dropped_by`, `fe_step`, `fe_stage` and the `escalation` origin; `column_stats_` gains `fe_step`; `mi_greedy_candidates_` lists all MI-greedy columns.
- `fe_admission_ledger_` lists admitted pair candidates; `fe_rejection_ledger_` records more gates (`inert_leaf`, `additive_fusion`, `raw_redundancy_drop`, `residual_rescue_prune`, `final_subsumption`, `selection_compaction`, `dominated_by_operands`).
- `fit_meta_` gains `mi_confidence_kind`, `mi_confidence_is_pvalue`, `fe_probe_failures` and the resolved binning scheme, rule and cap; `MLFRAME_FE_PROBE_STRICT=1` makes failing probes raise.
- CLI `mlframe-tune-kernels ensure` tunes only missing or stale kernel choices (`--check`, `--only gpu|cpu`, `--if-cuda`, `--max-minutes`, `--advisory`); `refresh-all` re-sweeps everything.
- Env switches restoring the previous path (`=0`): `MLFRAME_GRAM_DEVICE`, `MLFRAME_QUANTILE_CODES_DEVICE`, `MLFRAME_GATE_BATCHED`, `MLFRAME_CREDIT_DESIGN_DEVICE`, `MLFRAME_CREDIT_NULL_DEVICE`, `MLFRAME_FE_CREDIT_GPU`, `MLFRAME_JMIM_DEVICE`, `MLFRAME_HONEST_NULL_DEVICE`, `MLFRAME_FAMILY_BITS_V4`, `MLFRAME_COL_MOMENTS_FUSED`, `MLFRAME_STRATA_WIDE`, `MLFRAME_PAIR_PERM_LUT`, `MLFRAME_QBIN_RADIX`, `MLFRAME_SORT_XY_PAIRS`, `MLFRAME_GROUP_DISTANCE_W1_BATCH`, `MLFRAME_FE_ALS_FUSED`, `MLFRAME_FE_BASIS_FUSED`, `MLFRAME_FE_FOURIER_FUSED`, `MLFRAME_FE_WAVELET_FUSED`, `MLFRAME_FE_POOL_CM`, `MLFRAME_MODULAR_GATE_FIRST`, `MLFRAME_CRIT_DTYPE_RELAXED` (float64 FE data); full list in `docs/ENVIRONMENT_VARIABLES.md`.
- Other env knobs: `MLFRAME_NONPOLY_ACC64`, `MLFRAME_SHUFFLE_GEN=sort`, `MLFRAME_HONEST_ACCEPT_PRE_SCAN=block`, `MLFRAME_CREDIT_SPECULATE`, `MLFRAME_CREDIT_THREADS`, `MLFRAME_CREDIT_SHORTLIST`, `MLFRAME_FE_PLANNER`, `MLFRAME_FE_LAZY_BIN_POOL`, `MLFRAME_ORTH_SHARED_MEMO`, `MLFRAME_FE_LAZY_REPLAY_MIN_ROWS`, `MLFRAME_DEGENERATE_SCAN_ROWS`, `MLFRAME_FE_HYBRID_VARIANT_CONCURRENCY`, `MLFRAME_FE_STAGE_CONCURRENCY`, `MLFRAME_CMI_PARALLEL_MIN_CANDS`, `MLFRAME_PINNED_STAGING_MAX_MB`, `MLFRAME_SORT_ROOM_TRACE`.
- Opt-in env switches, off by default: `MLFRAME_FE_PAIR_WORKERS`, `MLFRAME_MDLP_GPU_PRESORT`, `MLFRAME_FE_GPU_FUSED_GATE`, `MLFRAME_MODULAR_DROP_COPIES`, `MLFRAME_NUMBA_WARMUP_SKIP_PARALLEL`.
- `HurdleRegressor` (`mlframe.training.composite`) for zero-inflated targets, with `predict_event_proba`, `predict_magnitude` and `below_zero="no_event"`.
- `mlframe.training.targets.target_maturity_audit` flags right-censored cumulative targets (`censoring_likely` / `declining_level` / `stable`); the temporal audit surfaces it.
- Exact, reusable splits on `TrainingSplitConfig`: `id_column`, `split_ids_path`, `reuse_splits`, `test_start` / `test_end` / `val_start` / `val_end`, `train_before_holdout`.
- Missing-label options and reporting: `min_labelled_train_rows`, `min_labelled_val_rows`, `min_labelled_test_rows`, `min_labelled_calib_rows`, `metadata["target_rows"]`, and `labelled_rows` / `low_n` in the targets quality frame.
- Background rendering knobs `async_render_backend`, `async_render_workers`, `async_render_max_pending_mb`, and `ReportingConfig.diagnostic_splits` to limit diagnostics to some splits.
- `CompositeTargetDiscoveryConfig.tiny_rerank_backend` (default `"auto"` = worker processes; `"threads"` keeps the in-process pool).
- Interaction bases (`a__mul__b`, `a__add__b`, `a__sub__b`) are composite-target base candidates, recomputed from their parents and recorded in `base_recipes`.
- `CompositeTargetEstimator.predict_from_t` and `predict_with_pre_clip`; composite ensembles get y-scale metrics and a COMPOSITE vs RAW block in the suite verdict.
- Composite specs carry `honest_holdout_rmse_gain_se`; `min_honest_gain_z` (default 2.0) raises the ship floor to `max(constant, z x se)`.
- Regression label drift tests level, dispersion and upper-tail ratios (`DEFAULT_REGRESSION_REL_SHIFT_WARN_THRESHOLD`, 20%) beside the sigma test.
- Regression sensor trips are repeated at `save_mlframe_model` time; feature columns carrying the targets' naming prefix are reported as suspected leakage.
- `LinearModelConfig` gains SGD `early_stopping`, `validation_fraction`, `n_iter_no_change`; `ModelHyperparamsConfig` declares 19 former pass-through knobs as optional fields.
- Crash diagnostics: `enable_crash_reporting` writes a persistent faulthandler log with phase markers (`MLFRAME_CRASH_LOG_DIR`) and a heartbeat (`MLFRAME_CRASH_HEARTBEAT_S`); runs log interpreter, library versions and commit pressure.
- CatBoost GPU fits are monitored (`MLFRAME_CB_GPU_MONITOR_S`) and runaway or over-budget fits stop keeping the model (`MLFRAME_CB_GPU_RUNAWAY_FACTOR`, `MLFRAME_CB_GPU_SNAPSHOT_S`).
- Notebook training-progress widget `mlframe.training.callbacks.TrainingProgressWidget` via `progress_widget=True`; `UniversalCallback` records `iter_history` and `ram_history`.
- `greedy_backward_elimination` and `iterative_zero_importance_pruning` take `return_trace=True` for the per-round elimination order.
- Public re-exports: `mlframe.feature_selection.extract_selected` / `support_mask_from_selector`, `mlframe.training.stratified_split` / `stratified_split_3way`, discovery `benjamini_hochberg_reject` / `benjamini_yekutieli_reject` / `bootstrap_gain_p_value`, `acf_fft`.
- `mlframe.core` utilities: `recency_weights`, `robust_location`, `proportion_stats`, `matrix_seriation`, `set_similarity` (incl. `kuncheva(clamp=...)`), `binning` (bin smoothing), `composite_similarity` (LENKOR metric learning).
- Metrics: `fast_epsilon_band_accuracy`, `fast_rel_mae`, `fast_mrae`, `fast_percent_better`, `fast_logcosh_loss`, `fast_rmspe` (the suite reports RMSPE and LogCosh), `optimal_threshold`, `cumulative_gains_curve`, `lift_curve`, `gains_table`, `exploss`, `weighted_kappa`, `quadratic_weighted_kappa`, `optimal_ordinal_cutpoints`, `apply_cutpoints`.
- FE primitives: `per_group_recency_weighted_mean` / `_mode`, `per_group_behavioral_stability`, `nadaraya_watson_smooth`, categorical co-occurrence SVD, `fuzzy_partition_encode`, and graph features (`graph_neighbor_aggregate`, `graph_structural_features`, `knn_graph_edges`, `shared_attribute_edges`, `link_prediction_features`, `graph_spectral_features`).
- `mlframe.feature_selection.ace_select` (ACE significance filter), `mlframe.models.ensembling` (`caruana_greedy_selection`, `rank_average_blend`), `mlframe.models.rf_proximity`, `mlframe.inspection.friedman_h_statistic` / `pairwise_interaction_strength`.
- `PreprocessingExtensionsConfig` wires eight opt-in composite FE steps into the suite; `train_mlframe_models_suite` takes `auxiliary_events_df` for event-table joins.
- Synthetic datasets with ground truth: `mlframe.data.datasets.generate` turns a `DatasetSpec` into data plus `GroundTruth` (exact `ceiling()` and `mi_reference()`), with a scenario library of named beds, `from_real`, `frames.py` and `replay.py`.
- Dataset spec features: copulas, `ar1` / `random_walk` families, proxy edges, latent parents, `NoiseSpec`, `MissingnessSpec`, `BasisTerm` (incl. `group_effect`, `log_abs_sin`), `power` on `ratio`, multiclass/ordinal/count targets.

### Changed

- On a wide frame, the collinearity pass of MRMR's degenerate-column audit runs beside the fit; `degenerate_columns_` is complete when `fit` returns. `MLFRAME_DEGENERATE_AUDIT_BACKGROUND=0` runs it before the fit goes on.
- Additive fusion keeps a fused sum only when it does not worsen the out-of-fold error (`MLFRAME_FE_FUSION_OOF_GATE=0` restores), reads the continuous target, and is offered the finished selection.
- Dense projections are no longer pair-search operands (`MLFRAME_FE_PROJECTION_OPERANDS=1` keeps them); a pair whose winner is an honest 1-D summary of an interaction is admitted (`MLFRAME_FE_PAIR_INTERACTION_GATE=0` off).
- The FE pair stage codes engineered columns at the raw operands' resolution; `MLFRAME_FE_PAIR_NBINS_LEGACY=1` restores `quantization_nbins`.
- FE pair gates take their debias and uplift bars from shuffle/permutation nulls instead of Miller-Madow alone or a bare 1.0.
- Large pair families above `MLFRAME_PAIR_FAMILY_EXACT_MAX_MCELLS` (default 400) million cells are decided by the null-MI floor alone; large-pool maxT floors are subsample-scaled (`MLFRAME_FE_PAIR_FLOOR_SCALED=0` exact).
- A SIR direction column is kept only when it beats the additive fit of its own source columns.
- The held-out residual prune keeps a column only when its gain reaches `fe_residual_rescue_min_relative_gain`.
- FE auto-escalation spends `fe_escalation_max_pairs` on the pairs with the most interaction content, not the highest raw joint MI.
- The raw-MI noise floor is bounded between the analytic independence quantile and the strongest raw column.
- Out-of-fold warp accepts a column only when its gain is also significant on the central 95% of the column's range.
- Wavelet FE emits the support indicator `|psi|` (recipe flag `box`) when it beats the signed Haar leg.
- Target mix checks a forward block on non-stationary targets, including the `TargetOffsetRegressor` offset decision.
- The serial Fleuret confirm reports the add-one p-value once its permutation budget is at least 19; a clean null at the default budget gives confidence 0.99, not 1.0.
- The composite MoE gate keeps lag unless an expert wins by 2 standard errors in groups of 20+ rows (`moe_gate_min_gain_z`, `moe_gate_min_group_rows`; `MoESelectionGate`).
- `median_residual` / `quantile_residual` grow their bin count with training rows; `monotonic_residual` uses weighted isotonic regression.
- Discovery skips right-tail compressors on left-skewed targets and curved compressors on zero-inflated ones, and drops constant, affine or equivalent specs before training.
- `honest_rmse_gate_sample_n` defaults to 30000 (was 20000).
- Adversarial fold selection subsamples above `max_union_rows` (default 400000) instead of skipping; `build_test_like_validation_fold(max_fit_rows=...)`, `0` for full fits.
- `per_group_prior` / `per_group_mean` shrink group means toward the global mean, so one-row groups no longer predict exactly 0 or 1.
- `quadratic_weighted_kappa` and `weighted_kappa` are reported for multiclass targets only; rank-fusion ensembles (`rank_average`, `rrf`) are built only for learning-to-rank targets.
- Huber recommendations follow one ladder across components, and the analyzer emits `cb_kwargs` for CatBoost.
- `SimpleFeaturesAndTargetsExtractor` keeps a missing classification label as NaN instead of refusing the column.
- `HurdleRegressor` accepts up to 0.1% of rows below the point mass, and a declined target is logged with its reason.
- Binary reliability charts show `PRF` and `PRF_TUNED` (F1-optimal on val) as separate tokens after `KS MCC BSS` in `title_metrics_template`.
- Charts on heavy-tailed data use asinh axes; the target distribution report shows `min`, `max` and point masses.
- One warning names every suite-end step lost to a missing calibration slice and the `calib_size` knob that restores them.
- The composite MoE gate says at INFO when `group_column` is not among the features; keep that column among the features to enable it.
- `GroupAwareMRMR` is renamed `CorrelatedFeaturesSelector` (`mlframe.feature_selection.filters.correlated_features`); the old name is a deprecated subclass.
- BorutaShap, ShapProxiedFS, ForwardSelect, GreedyBackwardElimination, ZeroImportancePruning and CascadeSelect take `random_state` from the suite seed when unset.
- `from mlframe.data import *` no longer exports third-party modules (`np`, `pd`, `stats`, `njit`, ...).
- The `[gpu-cuda11]` and `[transformer_gpu_cuda11]` extras are limited to Python < 3.13.

### Removed

- `CompositeTargetEstimator` parameters `moe_gate_enabled`, `moe_shrink_rtol`, `moe_tie_rtol`, `moe_min_group_rows`, `moe_failsafe` (never read); use `CompositeTargetDiscoveryConfig.moe_gate_*`.
- `TreeModelConfig` and `NGBConfig`; use `ModelHyperparamsConfig`.
- Config fields `coverage_weight` and `cont_nbins`, and the `MLFRAME_FE_PLAN_REPLAN_TOL` env var.

### Fixed

- MRMR's pair permutation floor on the GPU above 65535 rows no longer inflates the null MI of a pair whose second operand has a single bin, which raised the floor and could reject genuine pairs.
- `MRMR.fit` on a frame of 50000 or more rows with repeated column names raises its "duplicate column names not supported" `ValueError` instead of an `AttributeError`.
- MRMR brings back a raw column dropped as covered by engineered columns when a later stage removes all of those columns.
- MRMR no longer carries raw-drop decisions from one `fit` into the next on the same instance.
- MRMR keeps raw columns on small samples where the final subsumption pass cannot check their held-out linear value.
- Binned aggregates of pure-noise columns are kept less often: the linear-usability check now scores the replayed per-cell column as well.
- MRMR no longer picks a high-cardinality noise column as the stand-in when every engineered candidate is rejected.
- MRMR no longer keeps correlated copies of signal columns, or several transformed forms of one copy, beside the signal columns' own forms.
- MRMR pair FE: out-of-fold target-encoded columns (ordinal patterns, k-fold target encoding) are no longer composite operands, so a composite admitted on out-of-fold values cannot serve a different full-data replay.
- MRMR binned-aggregate FE: the redundancy gate also conditions on the column's own cells of its group column, so an aggregate of a noise column no longer passes as a relabelling of the group's bins and displaces the real basis feature.
- MRMR: an unseeded fit draws its permutation-null shuffles from a fixed base seed on the host path too, as the device paths already did, so the null floors no longer change from run to run.
- MRMR cross-basis triplets need every leg to add information beyond the other two, so a noise column riding on a signal pair no longer reaches the output.
- MRMR ordinal-pattern, conditional-residual and conditional-quantile-rank features no longer take a pure-noise column as reference, so `emit_both` no longer puts that noise column into the output.
- RFECV skips an identical refit again: the stored fit signature kept its sample-weight, group and timestamp slot instead of overwriting it with the params.
- Recipe replay runs a registry unary's Python function when its compiled form raises, so a broken numba cache entry no longer drops every recipe using it.
- MRMR conditional-residual and conditional-quantile-rank features keep a conditioner that says nothing about the target alone (`income` given `age`); it enters the pool through its joint gain with a significant column.
- MRMR no longer gains fitted attributes it never computed (such as `multioutput_supports_` under `multioutput_strategy=None`) when its FE stages run concurrently.
- MRMR with `verbose` no longer raises `KeyError` at the end of a fit whose screen made a DCD swap.
- MRMR on a frame with integer column labels (`pd.DataFrame(ndarray)`) kept only one raw feature; it now keeps every selected column.
- SIR direction features of MRMR no longer mix in noise columns whose loading is estimation noise.
- MRMR no longer loses a small real input term when the engineered columns that carried it are pruned as redundant with a credited form.
- MRMR builds one product of all factors when a target is a product of several credited forms, instead of separate pair products.
- Plug-in mutual information on a column with missing values no longer crashes the process (segfault / access violation) on a fresh numba cache.
- MRMR on a frame with integer column labels (`pd.DataFrame(ndarray)`) kept only one raw feature; it now keeps every selected column.
- SIR direction features of MRMR no longer mix in noise columns whose loading is estimation noise.
- MRMR no longer loses a small real input term when the engineered columns that carried it are pruned as redundant with a credited form.
- MRMR builds one product of all factors when a target is a product of several credited forms, instead of separate pair products.
- MRMR selection depended on free RAM (the low-memory path skipped vetoes) and on `PYTHONHASHSEED`.
- MRMR's fit cache could return another fit's `support_` after a refit or when a fingerprint could not be computed.
- GPU unary operators returned inf at 0 (`reciproc`, `invsquared`, `invqubed`, `invcbrt`, `invsqrt`) and 0 for NaN (`sign`, `signed`); device unaries now match the host.
- GPU kernels read float32 buffers as double (wrong values, corrupted CUDA context); device binning put edge values in other bins; B-spline columns were 0 at z = 1 in float32.
- Chatterjee's xi of a tied column depended on its batch position; the auto scorer's per-column bootstrap read double and selected different columns.
- Estimator fixes: weighted Huber IRLS of the Hermite basis, Pade replay axis, singular `cupy.linalg.solve` (now `LinAlgError`), `info_theory.entropy_chao_shen` on all-singleton counts.
- `mi_direct` mixed GPU plug-in MI with corrected nulls; the noise gate's reject count was one too strict; a skipped conditioning column lowered MRMR gains.
- DCD swap judged aggregates at the wrong resolution, and after a subsample swap read past the target (garbage relevances or an access violation).
- Credit parsimony could drop the signal column on heavy-tailed targets; it now honours `fe_drop_redundant_raw_operands=False` and keeps re-attached operands in `support_`.
- The ensemble-of-scorers basis FE layer emitted no column when most raw sources carried signal; `hybrid_orth_candidates_` missed pruned columns.
- `transform` skew or failure: categorical recipes ignored fit-time level folding, outer engineered operands replayed as zeros, non-replayable retentions were kept, missing prewarp specs raised `KeyError`.
- FE crashes and silent skips: duplicate-scan `AttributeError`, exhausted residual rescue, constant columns in `basis_route_by_moments`, string or pandas categorical columns, NaN pair operands.
- Mahalanobis-density, class-Mahalanobis and Fisher-LDA covariances overflowed in float32 and silently dropped all their columns.
- Bootstrap-MI scoring treated each value of a float target as a class, so the modular family found nothing on regression targets.
- The binned numeric aggregation gate kept noise columns; its binned columns that lift a linear fit were dropped behind their group column.
- Selection compaction dropped engineered features, hinge legs and missingness indicators that improve held-out linear fits.
- Noise admitted by pair FE: degraded operand copies, uninformative raw leaves, weak partners of a strong operand, pure forms not beating their better operand.
- Residual rescue removed a raw column instead of its engineered copy; additive fusion lost one half's signal; constant columns and duplicate pairs reached the selection.
- Raw-feature protection: float32 probe accepted collinear columns, noise columns were resurrected, string class labels disabled the probe.
- Small permutation budgets made the confirmation test reject every candidate, so pair FE never ran; `score_prospective_pairs` ignored one accept condition.
- A nested fit ended or extended its parent's `max_runtime_mins`; the CMIM and triplet-cross scorers ignored it.
- Crashes and hangs: macOS numba parallel aborts and target-mix lock hang, an FE frame-token deadlock, device sort OOM aborts (now `OutOfMemoryError`), Windows VRAM-oversubscription hangs.
- A seeded `screen_predictors` call left numba's RNG on its own seed; a subsampled screen raised a shape error in the honest null.
- `compare_selectors` dropped engineered picks; `estimate_features_relevancy(permuted_max_mi_quantile=0)` is treated like `None`.
- `greedy_backward_elimination`, `iterative_zero_importance_pruning` and `stochastic_bandit_selection` crashed with stratified splitters.
- `CountWeightedBlendEnsemble` auto-k now splits folds by entity and uses weighted error when sample weights are given.
- Security: feature-cache pickles are verified before unpickling (`PickleVerificationError`), `load_mlframe_model` loads the bytes it checked, the HuggingFace lock avoids shared temp.
- The infinity-to-NaN step of linear and MLP pipelines kept infinities in polars frames.
- `IdentityEstimator` / `IdentityClassifier` record `n_features_in_`; `RFECV.set_params` keeps grouped configs consistent so `clone` works; a failed loss-fallback refit restores parameters.
- Metric fixes: weighted calibration MAE is NaN for empty bins, kappas ignore absent labels, `get_tukey_fences_multiplier_for_quantile(0.5)` and invalid `proportions_significantly_different` inputs raise.
- The residual-band transformers leaked duplicate rows into their own baseline when the splitter carried groups.
- Missing labels: post-loop steps, string multiclass targets, empty val/test, diagnostics, discovery and stratification now use labelled rows; polars NaN labels became the positive class.
- `ordered_target_encode` with unlabelled rows produced an all-NaN column and zero lookups; `categorical_group_concat_auto_enabled` failed on every regression target.
- `LGBMRegressorWithDatasetReuse` / `LGBMClassifierWithDatasetReuse` trained a different booster on a cache hit carrying a stale `init_score`.
- Later targets trained on columns the unsupervised pre-screen had dropped; injected per-shape models were trained on every target.
- `HurdleRegressor` with two booster halves fell back to the linear strategy.
- Composite discovery: NaN broke the honest RMSE gate's constant null, `BrokenProcessPool` escaped the rerank, the narrowed transform list and `composite_recommendation` were ignored.
- Composite smearing that cannot score its residuals warns instead of silently turning off; the equivalence dedup kept an MI-only spec over an honest-RMSE one.
- CatBoost: Huber `delta` scales with the target's MAD, degenerate-fit RMSE refits no longer resume a stale snapshot, saturated robust-loss early stopping refits on RMSE.
- CatBoost GPU fits no longer fail their first attempt on callbacks; Ctrl+C during a CatBoost fit is raised as `KeyboardInterrupt`.
- Native crashes: LightGBM entered from several threads (`MLFRAME_LGB_SERIALISE=0` disables the lock), CatBoost polars Categorical text features, optional DLLs crashing on import.
- `charts["skipped"]` raised `TypeError` mid-run; composite y-scale scoring crashed on ensemble entries.
- The temporal audit misreported regression targets as unstable; regression label drift missed bulk shifts of heavy-tailed targets.
- Composite models' charts were never saved, and wrapped or ensemble models overwrote each other's charts and metadata.
- Chart and report fixes: CatBoost train curves vs `metric_period`, polars timestamps as 1970 or epoch numbers, plotly sizing and titles, separability, split verdicts, PSI dominated by timestamp encodings.
- Composite inverses: Yeo-Johnson/Box-Cox saturated past the asymptote, `logratio` mis-reconstructed near-zero rows (new `t_train_min` / `t_train_max`), `quantile_residual` collapsed on zero-inflated targets.
- Median/quantile residuals put a discrete base into one bin; `rolling_quantile_ratio_grouped` mis-scaled the first rows of unseen groups.
- Stratified screening samples fell short of `mi_sample_n` / `tiny_model_sample_n` on tie-heavy targets; the spatial-coordinate demoter demoted any tight cluster.
- Grouped transforms got no `groups` in tiny-model CV, auto-chain and WAIC; `fit_stacked` paired polars rows with wrong targets for an unsorted train index.
- The leak-correlation filter dropped legitimate near-copies in float32 and columns with under three finite rows.
- `score_interaction_pairs` / `discover_interaction_bases` read MI on test rows; a wrong-length `train_mask` raises.
- The ensemble member gate could select on the test split and discarded NNLS/Caruana weights after excluding a member.
- The monotonic-decline stop was disabled for parameterised losses (`Huber:delta=...`, `Quantile:alpha=...`); `best_desired_score=0.0` was treated as unset.
- The suite's model cache reused a `.dump` trained on other hyperparameters, targets, rows or weights.
- `create_date_features` emitted cyclical features for unrequested date parts (`cyclical_periods=` requests them); a `timedelta` column crashed the sklearn bridge.
- The categorical drift snapshot silently did nothing on numeric-only frames; `row_wise_top_k_extreme_columns` padded with NaN instead of `None` under pandas 3.
- Spurious LightGBM "X does not have valid feature names" warnings; the heartbeat kept logging after the suite returned.
- InfoNet checkpoints load again; a `UserWarning` turned into an error is no longer swallowed by the top-K fallback.

## [0.9.0]

### Behaviour change

- **Breaking:** repackaged from a flat layout into `src/mlframe/` sub-packages; update imports accordingly.
- Corrective mechanisms (honest holdout selection, stratified FE subsampling, cluster-medoid RFECV pre-reduction, calibrated permutation-null gates) default on; opt out to restore legacy behaviour.

### Added

- `train_mlframe_models_suite` for end-to-end multi-model training, calibration, feature selection and reporting.
- Multiclass, multilabel, quantile regression and learning-to-rank targets.
- Composite-target discovery: dominant-base composite targets with a fitted transform, predicted on the original y-scale.
- Feature-selection suite: MRMR, RFECV, BorutaShap, ShapProxiedFS and hybrid selectors, configurable from the suite.
- `feature_engineering.transformer` subpackage (row-attention aggregates, orthogonal-polynomial bases, univariate/pair FE) and the `fe_auto` meta knob.
- Feature handling: text-vs-categorical detection, TF-IDF/hashing text encoding, embedding providers, leakage-safe target encoders, two-tier feature cache.
- Reporting backends (matplotlib, plotly), calibration and multi-target panels, pre-training dummy-baseline reports and baseline diagnostics.
- Feature/label drift detection and reporting with opt-in auto-action.
- Typed (Pydantic) training, reporting and feature configs.
- Optional GPU acceleration (cupy/CUDA) for feature-selection MI and SHAP kernels.
- Python 3.14 support.

### Changed

- Polars-native fast paths for CatBoost, XGBoost and HistGradientBoosting, with unified categorical handling.
- Composite-target ensemble default is `nnls_stack`.
- `BorutaShap` is sklearn-clone-able (works inside `GridSearchCV` / `Pipeline`).

### Removed

- `Normalizer_l2` preprocessing helper.
- `ensure_installed` runtime dependency installation.

### Fixed

- Statistical methodology of info-theory selectors: stratified permutation null, add-one p-values, KSG neighbour counts, noise-floor quantile sample size.
- Polars fast-path robustness: nullable/Categorical handling, category drift across splits, string-cache leaks, stale `cat_features`.
- MLP defaults no longer strangle linear signal; early stopping, eval-set normalisation and clone-safety fixed.
- Matplotlib figure leaks.
- Metadata pickle failures with duplicate mlframe installs, and artifacts written to CWD when `data_dir=""`.

[Unreleased]: https://github.com/fingoldo/mlframe
<!-- No v0.9.0 git tag/release exists on the remote yet; comparison/release links will be added once one is cut. -->
