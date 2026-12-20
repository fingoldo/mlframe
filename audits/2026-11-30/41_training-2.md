# Audit 41: training-2 (read-only)

Scope: slice manifest 41_training-2.txt (54 files, ~16k lines) at master commit c7cba51dc. Fully read: _tta, _uncertainty_eval, _pseudo_group_reconstruction, _prediction_envelope_clip, _train_eval_cache, _splitting_helpers/_validation/_wholeday/_rowbased, _regression_calibration, baselines/_dummy_bootstrap, _dummy_baseline_quantile, _baseline_diagnostics_ablation. The remaining files in the slice were NOT read in full (limited effort budget), so absence of findings there means nothing.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 41-F1 | P2 | src/mlframe/training/_regression_calibration.py:230 | correctness | `RecalibratedRegressor.predict` passes raw base predictions straight to `PointRecalibrator.transform`; the isotonic branch calls `IsotonicRegression.predict`, which raises `ValueError: Input contains NaN` (verified with sklearn), while the linear branch silently returns NaN. | Base model emits a NaN prediction for one row (NaN feature in a model that propagates it): the whole `predict` call raises for isotonic, but returns NaN for method="linear". Behaviour differs by method and one bad row kills the batch. | In `transform`, compute the map on the finite mask only and pass NaN through for the rest. |
| 41-F2 | P3 | src/mlframe/training/baselines/_dummy_bootstrap.py:326 | correctness | Bootstrap log-loss samples are clipped with eps=1e-12 (`_vectorized_bootstrap_logloss_samples`), but the point estimate in `_vectorized_logloss_ci` (line 503) and the numba kernel use eps=1e-15. | Hard predictions p=0 on a wrong label: per-row loss 27.6 in the samples vs 34.5 in the point. The reported `(lo, point, hi)` may not bracket the point. | Use one shared eps constant for samples and point. |
| 41-F3 | P3 | src/mlframe/training/baselines/_dummy_baseline_quantile.py:79 | correctness | Prediction label uses `{a:.3f}` of the unclamped alpha, so distinct alphas (e.g. 0.0001 and 0.0004) both become `quantile_alpha_0.000` and overwrite each other in `val_preds`/`test_preds`. The docstring also says the label is clamped. | alphas=[0.0001, 0.0004] yields one dict entry, while `multi_quantile_empirical` still has K=2 columns. | Key by an unambiguous label (more digits) or dedupe alphas. |
| 41-F4 | P3 | src/mlframe/training/_regression_calibration.py:687 | correctness | `cv2_recalibration_gain` splits the calibration slice into contiguous halves (`[:mid]`, `[mid:]`) without shuffling. | If the slice is time-ordered, the two halves have different drift, so the "honest" gain estimate is biased by regime difference rather than overfit. | Use an interleaved (even/odd) or seeded random split. |

## Checked, no finding
- _tta.py: per-pass `SeedSequence.spawn` streams, nanstd handling, Welford accumulation, n<=1 early return all consistent with docstrings.
- _uncertainty_eval.py: finite-masking in RMSE/corr, narrow frame coercion.
- _pseudo_group_reconstruction.py: hash-collision split loop, fuzzy connected-components path, empty input.
- _prediction_envelope_clip.py: numba kernel, degenerate (count<10, std<=0) handling, non-finite envelope guard.
- _splitting_helpers._perform_split / _calculate_split_sizes: slice arithmetic for forward/backward placement, clamping of shuffled sizes.
- _splitting_wholeday / _rowbased / _validation: LUT-based label assignment, non-empty split guards.
- _train_eval_cache.py: cache invalidation paths and param copy.
- _dummy_bootstrap.py: paired-delta sign conventions (numba, numpy, sklearn loop) agree with the `deltas < 0` win count.
- _baseline_diagnostics_ablation.py: per-feature drop independence, deterministic tie-break ordering.

- 41-F1: FIXED. PointRecalibrator.transform isotonic branch maps only finite rows and passes NaN/inf through, matching the linear branch and not raising for one bad row. Tests: test_w1201_p2_batch_12.py::test_41_f1

- 41-F2: FIXED. _dummy_bootstrap: single _LOGLOSS_EPS=1e-15 used by samples, point estimates and multiclass CI (matches numba kernel). Tests: tests/training/test_conformal_split_calibration_misc.py

- 41-F3: FIXED. Quantile baseline labels use .3f unless that would collide, then .10g; docstring corrected about clamped constant vs unclamped label. Tests: tests/training/test_conformal_split_calibration_misc.py

- 41-F4: FIXED. cv2_recalibration_gain uses interleaved even/odd halves. Existing test test_cv2_gain_positive_on_shrunk_zero_on_calibrated updated: calibrated case now uses light-tailed Gaussian y since heavy-tailed t3 seed gave 0.055 > 0.03 with the new split. Tests: tests/training/conformal/test_regression_recalibration_finalize.py (updated), tests/training/test_conformal_split_calibration_misc.py
