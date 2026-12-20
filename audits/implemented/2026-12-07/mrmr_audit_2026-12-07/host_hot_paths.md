# HOST — mrmr_audit_2026-12-07

Read-only audit of host (CPU) hot paths against `6ddfc01fe`. Sampled, not exhaustive: the scope is about 150 modules and I read the loops and call sites that the grep patterns (Python `for` around njit calls, pandas column writes, float64 casts, per-iteration dispatch, nested njit) exposed. `_orth_dedup.py` does not exist in the tree. `_fe_batched_mi.py` and `_mi_*.py` were only grepped.

## Scope

- `filters/_feature_engineering_pairs/`: `_pairs_setup.py` (569 LOC), `_pairs_score_steps.py` (885), `_pairs_materialise.py`, `_pairs_chunks.py`, `_pairs_dispatch.py`, `_pairs_score_helpers.py` (506), `_pairs_core_steps.py`, `_pairs_emit_extval.py` (call sites)
- `filters/_orthogonal_jmim_fe.py`, `_orthogonal_ksg_mi_fe.py`, `_orthogonal_copula_mi_fe.py`, `_orthogonal_xi_fe.py`, `_orthogonal_dcor_fe.py`, `_orth_auto_scorer_fe.py`
- `filters/_binned_agg_cheap_mi.py`, `_binned_numeric_agg_fe.py` (host parts)
- `filters/_permutation_null.py`, `filters/_hermite_fe_optimise_parts.py`, `filters/_numba_utils.py` (`_joint_mi_3d_njit`, line 86)
- `filters/discretization/__init__.py` (890), `filters/correlated_features.py`, `_dcd_pair_su_batch.py`, `_group_distance_fe.py`, `_fe_interaction_prerank_kernels.py`
- Not reviewed: `_periodic_fe.py`, `_fe_batched_mi*.py` bodies, `_mi_*.py` bodies, `_family_maxt_gate*.py` host parts, `discretization/_kernels.py`, `_quantile_radix.py`.

Ranking is by expected gain on the 100000 x 1000 fit unless noted. No speedup below was measured by this audit; each has a bench plan.

## Findings

### HOST-1 — JMIM host score is a Python loop of njit calls per (candidate, reference)  [P2]
**Where:** `_orthogonal_jmim_fe.py:277-300` (`_jmim_min_score`), `:302-317` (`_jmim_scores_host`, a `ThreadPoolExecutor` built per call).
**What:** for each candidate, `for k, z_c in enumerate(sel_bins_c): mi = float(_joint_mi_3d_njit(x_c, z_c, y_bin_c, K_x, K_z, K_y))` (line 286-291), with an early exit at zero. Each call allocates `np.zeros((K_xz, K_y))` (`_numba_utils.py:90`). The candidates run on threads through `pool.map`.
**Why it is costly:** candidates x references Python-to-numba crossings, each with an allocation, plus a thread pool per call. The source comment at `:209-212` records the host at 2.68 s for 100k rows x 40 refs x 150 candidates, and the device twin (`_jmim_scores_device`) only ties it alone. The loop is the kernel's shape the brief describes: fuse the whole per-candidate body into one call.
**Fix:** one `@njit(parallel=True, nogil=True, cache=True)` kernel `_jmim_min_over_refs(eng_bins2d, eng_ks, sel_bins3d, sel_ks, y_bin, K_y, has_support, out)` with `prange` over candidates, an inner reference loop with the same early exit, and a per-thread count buffer allocated outside the loop. Keep `_jmim_scores_host` as the reference. The MI arithmetic and its order are unchanged, so the minimum is identical.
**Gate:** a nested `prange` under joblib threads deadlocks (the repo rule, `_pairs_materialise.py:86-93`). `_jmim_ktc` calls this from the threaded path, so the parallel kernel needs the `serial_main_thread` gate or a `nogil` serial variant for the threaded case.
**Bench:** new `filters/_benchmarks/bench_jmim_host_fused.py`: 100000 x 40 refs x 150 candidates, serial vs fused, best-of-5 with the event recorder (NUMBA.md section 2 point 4), selected features compared.
**Test:** `test_jmim_fused_min_matches_per_reference_loop` (equal minima on a support of 0, 1 and 5 members, and on an all-zero MI candidate that exercises the early exit).
- **Disposition**: FUTURE (at 100000 rows the JMIM scores run on the device twin by the `fe_jmim_device` KTC entry, so the host loop is the sub-crossover and no-GPU path only and not on the 100000 x 1000 critical path; a fused prange kernel needs the `serial_main_thread` gate and a bench, `bench_jmim_host_fused.py`, once a CPU-only profile shows it)

### HOST-2 — KSG missing-value path copies the whole row block per column  [P2]
**Where:** `_orthogonal_ksg_mi_fe.py:109-113` (`_ksg_mi_batch_with_missing`).
**What:** `for j in np.flatnonzero(~complete): rows = finite[:, j]; ... out[j] = _ksg_mi_batch(X[rows][:, [j]], y[rows], ...)`. `X[rows]` materialises all `p` columns of the selected rows, and then `[:, [j]]` copies one column of it.
**Why it is costly:** each incomplete column costs `n x p` copies, so the total is `O(k * n * p)` bytes for `k` incomplete columns. On a wide frame where many columns have NaN this is quadratic in the width. The regime is any frame with NaN in a large share of its columns.
**Fix:** `X[rows, j][:, None]` (one gather of `n_rows` values), or group the incomplete columns by identical `finite` masks and call `_ksg_mi_batch` once per group. The group fix is not free: KSG draws per-column noise, so the batched draws must reproduce the per-column stream (the earlier batching attempt was reverted for this reason, see the Prior-wave section).
**Test:** `test_ksg_missing_columns_match_per_column_reference` — a frame of 300 columns with 30 percent NaN in each, assert the output equals the per-column result to the last bit.
**Bench:** `bench_ksg_missing_rows.py`, 100000 x 300 with 30 percent NaN, peak RSS and wall before and after.
- **Disposition**: COMPLETED (single-column gather `X[rows, j][:, None]`, the same values and layout as the old form; `test_ksg_missing_column_gather.py` compares against the old form bit for bit; the frame of the 100000 x 1000 benchmark has no NaN, so no wall change is claimed; the grouped-mask batching stays out for the noise-stream reason the finding names)

### HOST-3 — pair-setup unary loop: per-call dispatch imports and strided column writes  [P3]
**Where:** `_pairs_setup.py:429-486` (`_materialise_one_unary`, called per (variable, transform)): imports at `:458` and `:460`, `unary_elementwise_backend_choice(...)` at `:463`, `gpu_compatible_unary_names()` at `:464`, and column writes `transformed_vars[:, i] = ...` at `:437`, `:439`, `:444`, `:474`, `:486`.
**What:** the backend choice and the `pyutilz` import run once per column. The writes go into the `(n, n_operands)` buffer column by column.
**Why it is costly:** the KTC `choose()` is memoised per dims (`_unary_elementwise_tuning.py:117-125` docstring), so the per-call saving is a lookup, not a sweep. The strided column write is the larger cost, and its size depends on the buffer layout, which I did not verify (`transformed_vars` is allocated outside this function).
**Fix:** resolve the backend once per `(n, location)` before the variable loop, and write columns into a Fortran-ordered buffer or into a contiguous scratch that is copied once. Verify the allocation layout first.
**Bench:** `bench_pairs_setup_unary.py`: 100000 x 100 operands, all plain unaries, time of `check_prospective_fe_pairs` setup with the current vs a hoisted backend choice.
- **Disposition**: REJECTED (measured 2026-12-07). `transformed_vars` is a C-ordered `(n, n_unique_keys)` float32 (`_pairs_core_parts.py:343`) and the pair kernels read it row-wise. Filling 100 columns of 100000 rows strided costs 0.103 s against 0.0045 s into a `(K, n)` buffer, once per setup; a transpose back into the C-ordered buffer would cost about what the strided fill does, so the layout change buys nothing. The backend choice per column is a memoised lookup of the same order as HOST-7 (microseconds per column).

### HOST-4 — permutation labels materialised as `(K, n)` int64 with a double copy  [P2, memory]
**Where:** `_permutation_null.py:513` (`_sequential_label_shuffles`) and `:827` (the triple variant): `y_perm = np.ascontiguousarray(classes_y).astype(np.int64).copy()`, then `y_perms = np.empty((k, n), dtype=np.int64)` (`:514`, `:828`), filled in a `for` loop.
**What:** `astype` already copies, so `.copy()` copies again. `y_perms` holds every label permutation at 8 bytes per cell before `batch_triple_mi_perm_batched` or the pair kernel consumes it.
**Why it is costly:** for n = 100000 and K = 1000 this is 800 MB of int64 held alongside the fit (the brief's "no extra allocations beside a big fit" rule). The labels are small class codes that fit int8 or int16.
**Fix:** drop the `astype(...).copy()` pair in favour of one `np.array(classes_y, dtype=<narrow>)`. Check whether the consumers accept a narrower dtype (their signatures were not read: unverified). Otherwise generate permutations in blocks of K.
**Test:** `test_sequential_label_shuffles_stream_unchanged` — the same permutations for the same seed at a narrower dtype, and peak allocation bounded by the block size.
- **Disposition**: COMPLETED in part, rest FUTURE (the redundant `astype(...).copy()` of the n-element vector is removed in both places; the audit assumed K = 1000 shuffles but the pair-floor K is `n_permutations` (200 at most by default), so `y_perms` is 160 MB at n = 100000 in the worst case and 20 MB at 25; narrowing it to int8/int16 needs the dtype of every njit and CUDA consumer (`batch_pair_mi_perm_batched`, `pair_mi_perm_matrix_cuda`, `batch_triple_mi_perm_batched`) checked and benched, deferred until a profile shows it)

### HOST-5 — discretiser prange over columns writes interleaved column slices  [P2, hypothesis]
**Where:** `discretization/__init__.py:717-719` (`_discretize_2d_array_njit`): `res = np.empty_like(arr, dtype=dtype)`, then `for col in prange(arr.shape[1]): res[:, col] = _discretize_array_impl(arr=arr[:, col], ...)`.
**What:** each iteration writes one column of a row-major result.
**Why it is costly, if `arr` is C-ordered:** adjacent columns of an int8 result share each 64-byte cache line across rows, so 64 threads writing neighbouring columns false-share on every row (NUMBA.md section 7.6 and 8, row I). Reads `arr[:, col]` are strided in the same way. The caller layout was not verified.
**Fix:** write into a `(k, n)` result (`res_t[col, :]`, contiguous per thread) and return `res_t.T`, or pass the input in Fortran order. The result must be the same array, so the transpose view is acceptable only if callers do not depend on C-contiguity.
**Bench:** `bench_discretize_2d_layout.py`: 1000000 x 256 float32 input, C vs F input and row- vs column-major output, best-of-5 with the thread count recorded. The gain is a hypothesis until this runs.
- **Disposition**: REJECTED (measured 2026-12-07). The (k, n) result with a returned transpose view was benched against the current kernel, both identical in output, best of 4, same process: 100000 x 1000 float32 4.10 s vs 3.76 s (8 percent), 1000000 x 128 5.25 s vs 5.12 s (2.6 percent). The per-column quantile sort dominates, so false sharing on the int8 result is not the cost; the view would also hand callers a non-C-contiguous array. This is the host fallback: the fit path uses the device radix discretiser. Bench script kept in the session scratchpad only.

### HOST-6 — copula residual columns: scipy rank and numpy bins per column, y re-ranked per column  [P2]
- **Disposition**: DONE-PART. The y rank is memoised per NaN pattern (at most 8 patterns per call); `test_columns_sharing_a_nan_pattern_reuse_one_y_rank` checks equality with the per-column reference and one y rank for four columns that share a pattern. The parallel kernel for the per-column rank and bin count is not written: the loop is reached only by columns with NaN and no profile names it.

**Where:** `_orthogonal_copula_mi_fe.py:377-394`: after the batched fast path, `for j in range(X_arr.shape[1])` with `col = X_arr[:, j]` (`:380`), and in the NaN branch `v = _rank_to_uniform(y_arr[finite])` (about `:387`) for every such column. `_rank_to_uniform` (`:85`) calls `scipy.stats.rankdata`, and `_bin_mi_uniform_pair` (`:103`) is pure numpy.
**What:** the all-finite columns go through the compiled `_copula_columns_njit` (parallel). The residual columns, those with NaN or on the slow list, run the Python loop. For each of them the target is ranked again on its own finite mask, so the same `y` ranking is recomputed for every column that shares a NaN pattern.
**Why it is costly:** `rankdata` and the bin table are called per column from Python. The `y` rank is not memoised by mask. How many columns reach the loop depends on the `fast` classification, which I did not trace (unverified).
**Fix:** a parallel njit kernel that takes a per-column validity mask and does the rank and the bin count in one `prange` (the rank of `y` memoised per distinct mask within the call). Keep the existing loop as the reference.
**Test:** `test_columns_sharing_a_nan_pattern_reuse_one_y_rank` — equality with the per-column reference and one y rank for columns that share a NaN pattern.
- **Disposition**: FUTURE. Read 2026-12-07: the Python loop at `_orthogonal_copula_mi_fe.py:377` is reached only by columns with a non-finite value (or a non-finite y); every all-finite column goes through the batched kernel or the device block (lines 349-375). So the path costs nothing on a NaN-free frame and was not measured on a NaN-heavy one. The fix is a new parallel kernel with a per-column mask; it is worth building only after a profile of a frame with NaN shows this loop. The y rank already is hoisted for the all-finite case (`v_full`).

### HOST-7 — kernel-tuning lookup per raw pair, not memoised per (n, K)  [P3]
**Where:** `_feature_engineering_pairs/_pairs_dispatch.py:162` inside `_tuned_noise_gate_backend` (`:128-178`), called once per raw pair.
**What:** `KernelTuningCache.load_or_create().get_or_tune(..., dims={"n_rows": n, "n_cols": K}, ...)`. The cache object is a singleton (the comment says so), but each call still performs the lookup and builds the `code_version` argument.
**Why it is costly:** the cost is not measured. With thousands of raw pairs it is worth one measurement.
**Fix:** `functools.lru_cache` on `(n, K)` inside the function, or hoist the call out of the per-pair loop when `n` and `K` are constant across the pair loop.
**Bench:** time 10000 calls of `_tuned_noise_gate_backend(100000, 100)` against a local dict memo.
- **Disposition**: REJECTED (measured 2026-12-07). `_tuned_noise_gate_backend(100000, 100)` costs 17.9 us per call (10000 calls after warm-up); thousands of raw pairs are tens of milliseconds, below the run-to-run spread, so an `lru_cache` would not be visible.

### HOST-8 — float64 scalar division in the float32 materialise kernel  [P3]
**Where:** `_pairs_materialise.py:115`, `:138`, `:183`, `:205`, `:222`, `:243`, `:398-424`: `np.float32(np.float64(a) / (np.float64(b) if b != zero else 1e-9))`.
**What:** the operands are float32 and each division is done in float64 and cast back.
**Why it is costly:** on the scalar path a float64 divide is about twice the throughput cost of float32 on x86, so the division is the inner loop's cost. The gain is small against the binary search that follows, and the code keeps float64 to match the numpy `bin_funcs` bit for bit.
**Fix:** a float32 division variant gated by selection equivalence, not bit identity (the repo's bar, `feedback_selection_equivalence_beats_bit_identity_float64`). Only worth it if the materialise kernel is a measured share of the fit.
**Bench:** `bench_materialise_f32_div.py`: K = 2000 columns, 100000 rows, selected features equal.
- **Disposition**: DONE on the device. `_gpu_resident_materialise.py`: the row-major kernel divides with `__fdiv_rn` like the column-major one (same bits, test_materialise_div_float_quotient), and ratio_abs runs in single precision in all three kernels (within one float ulp of the double value; test added). The fit 100000 x 500 selects the same three columns (124.9 s against 140.0 s, GPU 34.8 against 31.5 percent, one run each after the recompile run). The host njit kernel keeps the double divide.

### HOST-9 — bootstrap fallback re-gathers the resample for each scorer  [P3]
**Where:** `_orth_auto_scorer_fe.py:247-258` (`_bootstrap_lcb_per_scorer`, the branch when `pre` is None): `for s in SCORER_NAMES: ... for b, idx in enumerate(boot_idx): vals[b] = scorer_call(s, x_full[idx], y_arr[idx], int(random_state) + b)`.
**What:** `x_full[idx]` and `y_arr[idx]` are gathered again for each of the scorers, with the same `idx`.
**Why it is costly:** `len(SCORER_NAMES)` extra gathers per bootstrap per column. Only on the fallback branch; whether it is reachable on the default route is unverified.
**Fix:** gather once per `b` and loop the scorers inside.
- **Disposition**: DONE. `_bootstrap_lcb_per_scorer` gathers `x_full[idx]` and `y_arr[idx]` once per bootstrap draw and loops the scorers still missing from `pre` inside; the LCBs are identical (`test_single_gather_per_draw_and_same_lcbs` compares with the previous per-scorer loop, with and without `pre`, and counts gathers: two per draw). The existing auto-scorer tests pass (15 passed). No wall claim: the fallback branch is reached only without the batched values.

### HOST-10 — njit kernel defined inside a lazy getter, with fastmath  [P3, hazard]
**Where:** `_fe_interaction_prerank_kernels.py:244-250`: `global _NUMBA_FN` then `@numba.njit(parallel=True, fastmath=True, cache=True, nogil=True) def _prerank_corr_prange_kernel(...)` defined inside the getter.
**What:** a function defined inside a function. Its cache key is the `<locals>` qualname and its source is the getter's file. `fastmath=True` is set, and the kernel accumulates `|corr|` of user data.
**Why it is a hazard:** the brief's cache rule: stale cache entries are silent crashes (NUMBA.md section 7.7). Whether numba reuses the entry correctly for a nested function is UNVERIFIED here; check with `NUMBA_DEBUG_CACHE=1` on two runs. `fastmath=True` with NaN in `ZV` or `Yc` folds the NaN tests (NUMBA.md section 4.2), and whether NaN can reach it was not traced.
**Fix:** move the kernel to module level (the other kernels in this package are module level inside `if _HAVE_NUMBA:`, e.g. `correlated_features.py:61`). Use the set form of fastmath without `nnan`/`ninf`, or add a NaN pin.
**Test:** `test_prerank_kernel_nan_input_matches_reference`.
- **Disposition**: REJECTED (hazard checked 2026-12-07). The kernel has no NaN test to fold (only products, sums and `abs`), and with a NaN in one column the fast-math kernel returns NaN for exactly that column, as the numpy reference does (`test_prerank_numba_kernel_nan_column_matches_reference`). The cache of the nested function works: the first call in a fresh process compiled for 1.24 s, the second process took 0.02 s. Moving the kernel to module level would change its cache key for no behavioural gain.

### HOST-11 — `_xi` and `_copula` per-block Python loops  [P3]
**Where:** `_orthogonal_xi_fe.py:224-226`: `for s0 in range(0, finite.size, block): _score_block(...)` with `block = min(64, 64 MB / (8 n))`.
**What:** one njit parallel call per block of 64 columns.
**Why it is only P3:** the calls are block-sized, the per-call cost is small against the sort, and the block cap is a memory rule. Listed so the next wave does not re-open it as a loop-over-kernel finding without a measurement.
- **Disposition**: REJECTED. The finding lists itself as a note so the next wave does not re-open the loop without a measurement; there is no per-block cost to measure beyond the sort inside each call.

## Proposed tests (beyond the per-finding ones)

- `test_fe_parallel_kernels_gated_off_on_threaded_path`: with `serial_main_thread=False`, `_fe_use_parallel_kernels` returns False for every column count, so no `prange` runs under joblib threads (`_pairs_materialise.py:351-366`). Mutation-resistant: flip the gate and the test fails on the column count, not on a `None` check.
- `test_pair_materialise_serial_and_parallel_byte_equal` on random op codes including `ratio_abs` and `signed` with zero denominators (the `1e-9` branch at `_pairs_materialise.py:115`).
- `test_materialise_kernels_nogil_flag` asserting `nogil` on `_materialise_chunk_njit` and `_materialise_extval_njit`, so the GIL-free pool route does not silently regress.

## Prior-wave findings touching the cluster

- KSG batching across columns: tried on 2026-10-22 (`audits/2026-10-22/profiles/fe_hybrid_orth_auto_scorer_profile.md:17-21`), bit-identical, and reverted because the whole call did not get faster. HOST-2 is a different fix (the per-column row copy in the missing-value branch) and does not re-propose that batching.
- Prefix-batched JMIM device path: measured host 2.68 s vs device 2.59 s alone, kept by the KTC because of full-fit contention (`_orthogonal_jmim_fe.py:207-212`). HOST-1 targets the host loop, which is the path the KTC picks when the device loses.
- Per-column scorer loops in the orth auto scorer: already recorded (`fe_hybrid_orth_auto_scorer_profile.md:17`). HOST-9 is limited to the redundant gather.
- Pair candidate tracking loop (`_pairs_score_steps.py:361-368`): already hoisted by an earlier wave (its comment gives 1.30 to 0.80 us per candidate). Not re-raised.

## Verified-clean

- `_pairs_materialise.py:84-141` `_materialise_chunk_njit` is `nogil=True` serial; `_pairs_chunks.py:480-486` and `_pairs_score_helpers.py:238` take the parallel twin only on the serial main thread, with `parallel_kernel_entry()` at the call. The deadlock guard is correct as written.
- `_pairs_dispatch.py:65-79` `batch_mi_noise_gate_code_version` is memoised on first use; the per-pair `code_version` argument is not recomputed.
- `_binned_agg_cheap_mi.py:238` checks `np.isfinite(cv).all()` before `_cheap_mi_batch_njit` (`:356`, `fastmath=True`), so the fast-math NaN hazard is excluded at the call site.
- `_binned_numeric_agg_fe.py:476-506` extracts each group column once and memoises the aggregated columns in `_av_cache`; the group codes are hoisted (`_ct_by_fold`).
- `_hermite_fe_optimise_parts.py:35-53` fills all (candidate, basis) rows in one `prange` when every basis has an id; the per-column Python loop is only the unknown-basis fallback.
- `_orthogonal_xi_fe.py:124-226` sort and tie kernels are `parallel=True` with a `prange` over columns and no shared writes.
- `_permutation_null.py:127-134` uses per-thread scratch inside the `prange` body.
- `discretization/__init__.py:851-858` passes every argument by keyword, so the omitted-default dispatch cost in NUMBA.md section 3 does not apply here.
- Nested njit in `correlated_features.py:61`, `_dcd_pair_su_batch.py:67-128`, `_group_distance_fe.py:149-186` sits inside module-level `if _HAVE_NUMBA:` blocks, so no closure is rebuilt per call.
- `_pairs_setup.py:76-103` builds the synergy batch from one correlation call per chunk of 32 pairs. The per-pair warp is pair-specific (`fit_pair_prewarp_als`, `:156-160`), so it is not memoisable by variable.
- `_orthogonal_dcor_fe.py:283` casts only the `n_sample` rows to float64, and the cast is sized by the sample, not by `n`.
