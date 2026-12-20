# Audit 44: training-5 (read-only)

Scope: composite/discovery slice (61 files). Time-limited pass: risk-pattern sweep (hash, swallowed exceptions, RNG, sorts, caches) across all 61 files, then full reads of the flagged regions in _honest_holdout.py, _honest_oof_select.py, _incremental.py, _stacked.py. Not every file was read line by line. Master commit c7cba51dc.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 44-F1 | P2 | src/mlframe/training/composite/discovery/_honest_holdout.py:274 | silent-fallback | When `domain_check_fitted` raises, the exception is logged at debug and the fitted-domain refinement is dropped, so rows outside the fitted domain stay in `valid`. The same pattern is at _incremental.py:170. | A transform whose fitted-domain check throws (e.g. params missing a key) scores honest MI on rows where the inverse is undefined. Gain is computed on a wider row set than intended and nothing is visible at default log level. | Log at warning (as the sibling `domain_check` failure does) and either skip the spec or record the fallback on the spec. |
| 44-F2 | P3 | src/mlframe/training/composite/discovery/_honest_holdout.py:305 | correctness | The mi_y memo key uses `hash(valid.tobytes())`, a 64-bit hash with no collision check. `_row_digest.py` documents that this exact hazard (audit 34-F27) was fixed elsewhere. `_honest_oof_select.py:46` `prediction_key` has the same shape. | Two different valid masks with equal 64-bit hash return the other mask's mi_y. Probability is negligible, but it is an unguarded wrong-result path. | Use the `_row_digest` digest for the key. |

## Checked, no finding
- Salted `hash()` use in _honest_holdout.py:305 and _honest_oof_select.py:46 is process-local memo only, so no cross-run reproducibility issue.
- Subsampling in _honest_holdout.py, _honest_oof_select.py, _stability.py, _stability_check.py, _t_equivalence.py, _knn_budget.py and _yscale_holdout_gate.py uses seeded `default_rng` and sorts the chosen indices.
- `carve_screening_holdout` checks overlap between the stability-shared holdout and the train subsample before reusing it.
- The selection/report holdout split (_honest_holdout.py:~205-212) is disjoint and falls back to the whole holdout when too small.
- _stacked.py:160 swallowed exception is a benign frozen-attribute set.

- 44-F1: FIXED. A domain_check_fitted failure now logs at WARNING and skips the spec (honest-holdout leaves honest_holdout_gain unset; incremental returns NaN) in _honest_holdout.py and _incremental.py, instead of scoring on the wider row set. Tests: test_w1201_p2_batch_12.py::test_44_f1_incremental_*, test_44_f1_honest_holdout_*

- 44-F2: FIXED. mi_y memo key in _honest_holdout.py and prediction_key in _honest_oof_select.py now use rows_digest (blake2b) of the packed mask instead of hash(); prediction_key returns bytes. Tests: tests/training/composite/discovery/test_honest_prediction_key_digest.py
