# Audit 18: feature_selection-11 (read-only)

Scope: manifest 18_feature_selection-11.txt (52 files, ~15.7k lines) at master c7cba51dc. Fully read in this pass: the small and mid-size helper files listed under "Checked" (gate dedupe, sufficiency, extval fused kernel, entropy segments, NaN quantile codes, host/device permutations, gate-rank divergence, Fleuret prange, GBM seeder prefetch, alloc trace, pairs concurrent, fourier cap, fold cell stats, fit-scoped release, gpu policy, names-out helper). The large `_pairs_*` scoring/emit files and the `_gpu_resident_*` / `_gpu_batched` / `_gpu_pairs` files were NOT read in full; this is a partial audit, not full coverage of the slice.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 18-F1 | P2 | src/mlframe/feature_selection/filters/_gbm_seeder_prefetch.py:690 | resource | `prefetch_surrogate_seeds` overwrites `_PENDING[id(self)]` with a new future when an entry with a different key already exists, without cancelling or tracking the old future. The executor has `max_workers=1`, so the stale LightGBM job still runs first and the new job queues behind it. | The early prefetch (`prefetch_surrogate_seeds_early`, `classes_y` from `merge_vars` with the fit dtype) and the step prefetch (`classes_y` from the step kwargs) hash different bytes, e.g. on a dtype difference. Two 10-13 s seeder jobs are submitted. The matching result is delayed by the stale one, and `take_prefetched` then finds a key mismatch and runs the seeder a third time in place. | Before storing, `cancel()` the replaced future, and stash it so `drop_prefetched` can cancel it. Hash `classes_y` after normalising its dtype in `_key`. |
| 18-F2 | P3 | src/mlframe/feature_selection/filters/_feature_engineering_pairs/_pairs_sufficiency.py:122 | doc-drift | The `SUFFICIENCY_LOSS_MAX` comment says "out-of-fold R^2 within this share", but `interaction_verdict` (line 230) applies it to the MAE skill (`skill_g` vs `skill_ten`). | A reader tuning the 0.05 threshold against R^2 measurements gets a different effective bar, because MAE skill and R^2 differ on heavy-tailed targets. | Reword the comment to say MAE skill. |
| 18-F3 | P3 | src/mlframe/feature_selection/filters/_feature_engineering_pairs/_pairs_sufficiency.py:138 | correctness | `_rank01` breaks ties by row order (stable argsort), not by average rank, although the module advertises rank-transform invariance. A discrete winner column (quantile codes with few levels) or a discrete operand is spread over a range of `u` by row index, which is unrelated to y. | A 10-level winner code gives the `g` smooth within-level hat positions that are random with respect to y. The `g` fit is slightly noisier than the `add`/`ten` fits of continuous operands, which inflates `loss` in `interaction_verdict`. | Use average ranks for ties (`scipy.stats.rankdata`, method="average"), or map tied groups to one hat position. |
| 18-F4 | P3 | src/mlframe/feature_selection/filters/_gpu_alloc_trace.py:116 | thread-safety | `n_allocations` and `total_bytes` are incremented without the lock from every stage thread. The module-global `_STATE` also makes a second concurrent fit join the first fit's trace (`outer=True`), so its allocations are charged to the first estimator. | Two concurrent fits in threads: `gpu_alloc_trace_` of fit A includes B's stage-thread allocations, and the counters can lose updates. | Increment under `state.lock`. Key the state per fit (thread-local or per-estimator) instead of a process global. |

## Checked, no finding
- `_fold_cell_stats.py`: code-range validation, row-count validation, float64 accumulation in row order. Sound.
- `_fourier_detect_cap.py`: a negative env cap is parsed to a negative int, but the consumer (`_orth_extra_basis_fe.py:427`) guards `> 0`, so it is harmless.
- `_fit_scoped_release.py`, `_gpu_policy.py`, `_get_feature_names_out_shared.py`: failures are logged at warning or debug with a fallback that is explicit and safe.
- `_pairs_gate_dedupe.py`: fingerprints are only a prefilter and equality is confirmed on the codes, so a collision cannot merge unequal columns. The inverse mapping is correct.
- `_gpu_resident_extval_fused.py`: row-major layout `idx = i*K + c`, op index `c - e*n_ops`, per-dtype kernel cache under a lock. Sound.
- `_friend_graph_gpu_entropy_resident.py`: zero counts are masked, the weighted bincount covers all segments, and double precision is used.
- `_gpu_nan_quantile_codes.py`: the index `lo+1` stays inside the non-NaN prefix because pos < valid-1. NaN gets the top code, and infinite or too-few-values input returns None.
- `_gpu_host_permutations.py` and `_gpu_device_permutations.py`: LCG recurrence identical on host and device. The cache is lock-guarded, read-only, and keyed by content hash.
- `_gate_rank_divergence.py`: run-start bin tracking matches the documented rank-binner tie rule. The chunk-wise zeroing and the `ok` mask are correct.
- `_fleuret_confidence_prange.py`: permutations are seeded independently, the stop rule is applied in permutation order, and each thread uses a private data copy.
- `_pairs_concurrent.py`: ticket ordering, abort path, buffer pool return in `finally`, and in-order consumption are consistent. No deadlock found.
- `_gbm_seeder_prefetch.py`: the pending entry is dropped in `_run_fe_step` `finally`, so there is no long-lived leak. F1 covers only the overwrite case.

- 18-F1: FIXED. Replaced pending future is cancel()ed (effective when still queued); _key normalises classes_y to int64 so dtype differences no longer produce different keys. Tests: test_18_f1

- 18-F2: FIXED. SUFFICIENCY_LOSS_MAX comment now says out-of-fold MAE skill. Tests: text only

- 18-F3: FIXED. _rank01 uses scipy rankdata(method='average') so ties share one position; docstring corrected. Tests: tests/feature_selection/filters/test_pairs_sufficiency_rank_ties.py

- 18-F4: PARTIAL. Counter increments in _TracingAllocator.__call__ now happen under state.lock. Keying the trace state per fit instead of the process-global _STATE is left; it needs an owner decision on the thread-local/per-estimator design. Tests: tests/feature_selection/filters/test_raw_floor_columns_and_alloc_trace.py
