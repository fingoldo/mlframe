# Audit 20: feature_selection-13 (read-only)

Scope: 55 files of src/mlframe/feature_selection/filters (_honest_null_accept_bits .. _mi_greedy_cmi_fe_ktc) at master c7cba51dc. Only a subset was read in full (_ksg_cd_fast, _ledoit_wolf, _mi_aggregator, _ks_stability, part of _lazy_engineered); the remaining files were only grep-scanned for swallowed exceptions and salted hash() use, so this report is NOT a full-slice audit.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 20-F1 | P2 | src/mlframe/feature_selection/filters/_ks_stability.py:105 | correctness | Values are cast with `_crit_np_dtype()`, which is float32 by default (`_fe_usability_signal.py:159-170`), before the KS test. KS is rank based, so the float32 quantisation creates artificial ties and overflow to inf. The overflow is then silently dropped by `np.isfinite`. | A feature with magnitude around 1e9 (timestamps, ids) and a small shift between train and test: float32 has a spacing of 64 there, so distinct values collapse to ties and the KS statistic and p-value change. A column with values above 3.4e38 becomes inf, is filtered out, and reads as `measured=False` or a different sample. | Cast to float64 for the KS comparison. |
| 20-F2 | P3 | src/mlframe/feature_selection/filters/_mi_aggregator.py:94-99 | doc | The `genie_weights` docstring says `ridge` is a "Tikhonov term on the bias constraint". The code adds it to the variance diagonal (`V = diag(v + ridge)`), so the bias constraint rows stay unregularised. The "stays invertible when biases are nearly collinear" claim therefore does not hold, and `np.linalg.solve` can return huge weights instead of raising. | b = [1/N, 1/N*(1+1e-12)] gives a nearly singular system. `solve` does not raise, and weights of large magnitude with opposite signs are returned instead of the uniform fallback. | Fix the docstring, or check the condition number and fall back to uniform. |

## Checked, no finding
- _ksg_cd_fast.py: the Ross kernel's class-run indexing (base, fill, pos), the neighbour walk bounds, k = min(n_neighbors, cnt-1) with singleton classes dropped, and the blocked versus unblocked noise stream are consistent with the docstrings.
- _ledoit_wolf.py: the formulas match sklearn. The p==1 and beta==0 branches avoid a zero division when the data are constant.
- _mi_aggregator.py: the panel fault isolation logs at WARNING, not debug. Non-finite estimates are dropped.
- _ks_stability.py: the empty `feature_cols`, all-NaN column and split_frac validation paths are handled. The majority-vote threshold `n_unstable <= n_splits // 2` is a strict majority.
- _lazy_engineered.py (lines 160-200): `hash(idx.tobytes())` is salted per process but is used only for an in-process cache key. Prefetch failures are logged at INFO and re-raised by the reader.
- grep scan of all 55 files: swallowed exceptions are logged at debug only in best-effort GPU, telemetry or cleanup paths (_hsic_gpu, _joblib_safe, _ktc_fallback, _honest_null_presort_gpu). No salted-hash reproducibility issue was found.

- 20-F1: FIXED. _ks_stability.py: values cast to float64 for KS (removed float32 _crit_np_dtype and its import). Tests: test_w1201_p2_batch_08.py::test_ks_stability_runs_in_float64

- 20-F2: FIXED. genie_weights docstring corrected: ridge is added to the variance diagonal only; near-collinear biases can still give large weights, only an exactly singular system falls back to uniform. Tests: text only
