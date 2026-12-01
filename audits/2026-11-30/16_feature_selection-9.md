# Audit 16: feature_selection-9 (read-only)

Scope: slice of 44 filter files at master c7cba51dc. Fully read: _fe_content_memo, _family_columns_dedupe, _fast_host_ops, _fallback_probe, _fe_accuracy_gate_newton. The remaining files were only grepped for swallowed exceptions, salted hash and global RNG; they were not read in full, so this report is partial.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 16-F1 | P3 | src/mlframe/feature_selection/filters/_family_columns_dedupe.py:23 | correctness | `_partition_hashes` and `_same_partition_as_representative` index `label[c]`, `fwd[a]` and `back[b]` with raw codes. numba does no bounds check and wraps negative indices. `n_codes = cols.max()+1` is computed on the host with no check that `cols.min() >= 0`. The device twin documents that codes must be non-negative, but the host function does not enforce it. | A code matrix with a -1 missing sentinel makes -1 alias the last code slot. Distinct partitions can be merged or split without any error, and the same-partition guard shares the aliasing. Reachable only if `_family_maxt_gate` is fed negative codes, which I did not confirm. | Raise or return None when `cols.min() < 0`, as the device twin does. |
| 16-F2 | P3 | src/mlframe/feature_selection/filters/_fe_accuracy_gate_newton.py:76 | drift | The numba kernel and the BLAS path accept a step when `f_new <= f + 1e-11*abs(f)`. The NumPy reference twin accepts only `f_new <= f` (line ~190). The twin is documented as the reference the kernel is tested against, so the two can differ near the optimum. | Near convergence the kernel can take a step that raises the loss by about 1e-11 relative, and the twin returns None for the same input. Tests that compare the two to tight tolerance could disagree. | Use the same acceptance rule in all three. |
| 16-F3 | P3 | src/mlframe/feature_selection/filters/_fast_host_ops.py:120 | perf/safety | `ContentMemo.get_or_compute` runs `compute(a)` while holding the single `threading.Lock`. Concurrent callers serialize on a slow compute. A `compute` that re-enters the same memo deadlocks, since the lock is not an RLock. | Two threads memoising different heavy columns run one after the other. A nested `get_or_compute` hangs. | Compute outside the lock and insert afterwards, or use an RLock. |
| 16-F4 | P3 | src/mlframe/feature_selection/filters/_fast_host_ops.py:40 | correctness | `searchsorted_right` sends float16 columns to the numba kernel when `x.size >= 200000` and `x.dtype.kind == "f"`. Comparing float16 inside numba may not compile or may differ. The comparison is also not guarded against NaN in `edges`. | A float16 column of 1M rows with float16 edges raises a numba typing error instead of falling back to numpy. | Restrict the parallel path to float32 and float64. |

## Checked, no finding
- _fe_content_memo: the digest covers shape, dtype and content. Object arrays go through `hash_array`. Results are deep-copied on store and on hit. It is bounded and registered for release. A memo key failure falls back to an unmemoised call, logged at debug level, which is acceptable.
- _family_columns_dedupe: the grouping logic, the collision guard and the keep/inverse construction are correct. A collision returns None, which is the safe direction.
- _fast_host_ops: `_column_in_matrix`, `stack_columns`, `rows_of_columns`, `count_distinct_int` and the tiled transposes are sound for the non-negative offsets they check. `column_contiguous_frame` bails out when memory is short.
- _fallback_probe: logs at WARNING with throttling.
- _fe_accuracy_gate_newton: gradient, Hessian and ridge handling are correct, with the intercept unpenalised. Non-convergence and non-finite weights return None. NaN input ends in None.

- 16-F1: FIXED. unique_columns returns None for an empty matrix or one with a negative code, so numba no longer wraps the index. Tests: test_family_columns_dedupe_negative_codes.py

- 16-F2: FIXED. The NumPy Newton twin now accepts steps with f_new <= f + 1e-11*abs(f), the same rule as the kernel and the BLAS path. I added no test: a step-acceptance difference this small is not reproducible deterministically. Tests: none; existing test_fe_accuracy_gate_newton.py not run (it was in the earlier run that stalled)

- 16-F3: FIXED. ContentMemo.get_or_compute now computes outside the lock and inserts afterwards, so re-entry does not deadlock and slow computes do not serialise. Two threads can compute the same key at once; the second insert overwrites the first. Tests: test_fast_host_ops_float16_and_memo_reentry.py

- 16-F4: FIXED. The parallel searchsorted path is restricted to float32 and float64; float16 columns fall back to numpy. Tests: test_fast_host_ops_float16_and_memo_reentry.py
