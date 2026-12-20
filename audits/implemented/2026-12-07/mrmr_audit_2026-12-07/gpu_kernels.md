# GPU — mrmr_audit_2026-12-07

Read-only audit, git `6ddfc01fe`. Nothing measured: no GPU runs, no ncu/nvprof (Pascal host, counters need an elevated shell). Every timing below is a docstring claim or a pointer to an existing bench, not our measurement. Prior-wave dispositions were NOT checked (the `_DISPOSITIONS.md` / `_TRACKER.md` files were not read), so any finding below may already be dispositioned; treat as unverified against them.

## Scope

Sampled, not exhaustive: about 200 `*gpu*`, `*cuda*`, `_device_*`, `_fe_gpu_*` modules and the `_gpu_resident_*` family exist under `src/mlframe/feature_selection/filters/`. Read in full: `_device_sort_safe.py` (331 lines, sort section 226-331), `_bootstrap_rank_mi_tied_gpu.py` (425), `_ksg_cd_gpu.py` (~300 of the file read), `_ksg_cc_gpu.py` (120-165), `_orthogonal_xi_gpu.py` (100-220), `_bootstrap_rank_mi_gpu.py` (225-290), `_quantile_codes_gpu.py` (96-170), `_fe_gpu_vram.py` (36-110), `_gpu_resident_pair_mi.py` (140-160, 318-335, 640-715). Grepped only: `cp.(arg)sort|bincount|cumsum` and `MLFRAME_*` device switches across `*gpu*.py`.

## Findings

### GPU-1 — Device argsort of 2-D blocks is a Python loop of one cupy sort per vector  [P2]
- **Disposition**: COMPLETED (353ed9e70, fa777a48a: fused-kernel packed argsort routed for float32 blocks of 80000 to 200000 rows; nvprof occupancy 85/91 percent, DRAM 90 GB/s; full fit 243.2 s on against 255.5 s off)

**Where:** `src/mlframe/feature_selection/filters/_device_sort_safe.py:223` (`_PER_VECTOR_SORT_MIN_LEN = 80_000`), `:235-245` (`_sorted_per_vector`), routed from `device_argsort` at `:262-273` and `device_sort` at `:276-287`.
**What:** For a 2-D input with vector length >= 80 000 and more than one vector, `_sorted_per_vector` runs `for j in range(...): out[j] = fn(a[j])`, i.e. one `cp.argsort` launch (plus its own temporaries) per column/row. Callers that hit this with wide blocks: `_bootstrap_rank_mi_tied_gpu.py:296` (32 columns per sub-block, `device_dense_ranks`), `_ksg_cd_gpu.py:165` (float64 path, up to the column block), `_orthogonal_xi_gpu.py:133,135,142,194` (`_order_wide` and the float32 keys path), `_grouped_quantile_gpu.py:168`, `_group_distance_gpu.py:178`, `_tail_dependence_gpu.py:101`, `_permutation_null_resident.py:222`.
**Why it is costly:** the per-column launches are the pattern CUDA.md section 10 forbids, and it sits where the measured 6.7 % cupy sort/argsort GIL share lives. The file already contains the fix: `packed_f32_argsort` (`:315-330`) does one radix sort of `column | value bits | row` keys. Its docstring states 15 ms against 53 ms for 80 columns at 100 000 rows (a docstring claim, unverified here). It is used only by `_orthogonal_copula_gpu.py:148`. The loop also takes `sort_room` once per call and holds the pool lock, so w sorts mean w lock cycles.
**Regime:** n >= 80 000 with w >= 2 (the 100000 x 1000 fit). Below 80 000 the single batched call is used, and this is not checked.
**Fix:** in `device_argsort` (and `device_sort`) for a finite float32 2-D input, call `packed_f32_argsort` when `32 + row_bits + col_bits <= 64` (it returns `None` otherwise), then fall back to the loop. Keep the finiteness check the callers already do (`_ksg_cd_gpu.py:172` style). Remove the loop for the cases that fit.
**Test:** `test_long_vector_argsort_takes_the_packed_route_and_equals_the_per_vector_order` — for a (w=40, n=100 000) float32 block with ties (rounded values) and with -0.0, assert the packed order equals `np.argsort(kind="stable")` row for row, and that the per-vector branch is not taken (assert via a monkeypatched `_sorted_per_vector` call counter, not via timing).
**Bench:** `_benchmarks/bench_ksg_flat_two_pass_sort.py` already calls `device_argsort(xd, axis=1)` (line 43); add a variant timing `packed_f32_argsort` and the loop at (80, 100 000) and (40, 100 000), synchronized, warm, with the CUDA.md section 6 clock block.

### GPU-2 — Raw cupy sorts bypass the OOM guard; redundant int64 copy and a per-call recomputed sort  [P2]
- **Disposition**: COMPLETED (the three sorts of `mi_cc_columns_gpu` go through `device_argsort` / `device_sort`, the int64 copy is `copy=False`; `test_continuous_ksg_sorts_go_through_the_guarded_wrappers`; the per-target `ysorted` cache is left out: one sort of n values per call is not on the profile; the float64 upload note is unverified and untouched)

**Where:** `src/mlframe/feature_selection/filters/_ksg_cc_gpu.py:137` (`order = cp.argsort(Xd, axis=1).astype(cp.int64)`), `:146` (`within = cp.argsort(ys_pad, axis=2)`), `:150` (`ysorted = cp.sort(yd)`).
**What:** all three call cupy directly, not `device_argsort` / `device_sort`. `_device_sort_safe.py:329` says that a short pool makes thrust abort the process instead of raising, and the guard exists for that reason. Line 137's `.astype(cp.int64)` copies an array cupy already returns as int64 (cupy argsort returns `intp`, i.e. int64 on this host; unverified for every cupy version). Line 150 sorts `yd`, which depends only on the target, once per call of `mi_cc_columns_gpu` and not once per target.
**Why it is costly:** an abort in the pool path is a silent process death rather than the caught OOM the other paths get; the redundant copy and the per-call `ysorted` are avoidable allocations (CUDA.md section 2 / feedback rule on memoizing repeated deterministic work).
**Fix:** route 137/146/150 through `device_argsort` / `device_sort`; drop `.astype` after confirming the dtype; cache `ysorted` and `yd` with the `YSide`-style per-target object used in `_orthogonal_xi_gpu.py:107-124`.
**Test:** `test_continuous_ksg_sorts_go_through_the_guarded_wrappers` — the three sorts of `mi_cc_columns_gpu` go through the guarded wrappers; the repeated-target `ysorted` cache was left out (see the disposition), so no test pins it. As proposed: two calls with the same `y` return equal MI and the second call does not re-sort `y` (count calls).
**Also:** line 135 `cp.asarray(np.ascontiguousarray(X.T), dtype=real)` may upload float64 and cast on device when `X` is float64 (unverified cupy behaviour). If so, cast on the host first to halve the H2D bytes for the float32 build.

### GPU-3 — Two device-to-host syncs per column block where the comment promises one  [P2]
- **Disposition**: COMPLETED (3b6dacfc9: one transfer for the ok flags and the level counts)

**Where:** `src/mlframe/feature_selection/filters/_bootstrap_rank_mi_tied_gpu.py:291` (comment: "the read-back is one transfer after the last sub-block, not two syncs per sub-block"), `:303` (`ok = cp.asnumpy(ok_dev)`), `:304` (`n_levels = cp.asnumpy(top_dev)...`), `:292-302` (Python loop of 32-column sub-blocks, each with `device_argsort`, `take_along_axis`, `cumsum`, scatter).
**What:** the function does two `cp.asnumpy` calls, so two syncs per call, not one. Each call is per `_COLUMN_BLOCK` (128) columns, and `tied_replicate_mi_stream` then syncs again at `:360`. The sub-block loop issues a sort per 32 columns (GPU-1 cost).
**Why it is costly:** each sync drains the queue, so the host-rank overlap the docstring describes (`:356`) is broken on every block. Combined with GPU-1, a 100 000 x 1000 call makes about 8 sort launches per column block where one packed sort per block would do.
**Fix:** `cp.concatenate([ok_dev.astype(cp.int32), top_dev])` then one `asnumpy`; sort the whole 128-column block with `packed_f32_argsort` when the block is finite (the `ok` mask is computed first, and non-finite columns are excluded from the packed keys by replacing them with a sentinel and ignoring their ranks).
**Test:** `test_device_dense_ranks_read_the_flags_and_level_counts_back_in_one_transfer` — counts `cp.asnumpy` calls through a wrapper and asserts one for a block of three sub-blocks; `test_device_dense_ranks_equal_the_host_kernel` on (n=100 000, w=130) rounded values, asserting `rk`, `n_levels`, `ok` equal `dense_ranks_f32`.

### GPU-4 — Pool cache released on every call; the bootstrap walk re-uploads the matrix the tied path already holds on the device  [P2]
- **Disposition**: REJECTED (the claim does not hold in the source: the walk already reads its block through `upload_block`, which serves the frame store or the cell registry and otherwise keeps the block in the resident `frame_block` cache; the pool release at entry is documented at `_bootstrap_rank_mi_gpu.py:229` as the guard for thrust temporaries; the 2.6 GB H2D floor is not duplicated here)

**Where:** `src/mlframe/feature_selection/filters/_bootstrap_rank_mi_gpu.py:229` and `:286` (`_release_pool_cache(cp)` at the start and in `finally`), `:244` (`xd = _transpose_to_cm(upload_block(cp, arr, c0, c1)) + np.float32(0.0)`), `:253-260` (the non-packed fallback builds `keys` and `order` again).
**What:** every call releases the cupy pool's cached blocks before and after. The bootstrap walk uploads `arr` per column block per call. `_bootstrap_rank_mi_tied_gpu.py:314` serves the same kind of block from `_fe_frame_device_store.device_block(source[:, c0:c1])`, which avoids the upload when the frame store holds it.
**Why it is costly:** pool release forces cudaFree/cudaMalloc churn for the next call, and the upload repeats the H2D that the brief says is at its floor. Whether `arr` is the same matrix as the tied path's `source` is unverified; if it is, the 2.6 GB H2D of the 100 000 x 1000 fit is partly duplicated.
**Fix:** route `upload_block` through `device_block` when `arr` is a frame-store matrix; call `_release_pool_cache` only in the `except` path (OOM), not on every call; hoist `+ np.float32(0.0)` into the transpose kernel (it allocates a second block).
**Test:** none: the finding was rejected (see the disposition), so no test pins the behaviour it proposed (an `upload_block` that is skipped, a pool that is not released on success).

### GPU-5 — Per-sub-block allocations in the tied replicate loop  [P3]
- **Disposition**: DONE (partly). The int16 gather buffer and the float64 result buffer are allocated once per column block and sliced per sub-block (`part` is zero-filled on a reused flat buffer, so the kernel's stride is unchanged); `res` stays per block because it is handed to the pending D2H. `test_sub_blocks_reuse_the_gather_and_result_buffers` counts int16 allocations (one per block instead of one per sub-block); the equality tests with host MI pass (10 passed). No wall claim: the allocations come from the cupy pool, and a full-fit wall (run-to-run spread about 25 s) cannot resolve it. Writing `part` straight into `res[:, c_lo:c_hi]` was not done: the kernel indexes `part` with a stride of the sub-block width.

**Where:** `src/mlframe/feature_selection/filters/_bootstrap_rank_mi_tied_gpu.py:371` (`res = cp.zeros((n_rep, local.size), float64)` per column block), `:379` (`lv = cp.empty(...int16)` per sub-block), `:386` (`part = cp.zeros(...float64)` per sub-block, then copied into `res` at `:392`).
**What:** three allocations per sub-block, none reused. `part` exists only to be copied into `res`.
**Why it is costly:** pool churn at the same size on every sub-block; `_GATHER_BYTES` (128 MB, `:43`) keeps each allocation large, so the churn is real VRAM traffic on the 4 GB card.
**Fix:** allocate `lv` and `part` once per block at the sub-block maximum and slice; let the kernel write `part` directly into `res[:, c_lo:c_hi]` if the stride allows (otherwise keep one reused `part`).
**Test:** `test_sub_blocks_reuse_the_gather_and_result_buffers` — counts the int16 allocations through a spy across the sub-blocks and asserts one per block.

### GPU-6 — Launch geometry hard-coded behind `launch-ok` markers  [P3]
- **Disposition**: REJECTED (measured 2026-12-07, GTX 1050 Ti). `mi_cc_columns_gpu` at 100000 x 32 float32, best of 4 after warm-up, alternated twice: fixed 128 threads 0.1685 s and 0.1693 s; the width `block_size_for` picks (256 for both kernels) 0.1721 s and 0.1725 s, i.e. 2 percent slower. The two kernels are bounded by the radius search, not by the launch shape, so the helper's occupancy choice buys nothing. The trial change (a `_launch_threads` helper with an env switch to the fixed width) was reverted; the `launch-ok` markers stay. The bootstrap walk and the xi kernels were not touched (their markers record a warp-multiple and shared-buffer reason).

**Where:** `src/mlframe/feature_selection/filters/_bootstrap_rank_mi_gpu.py:268` (`walk((width * n_rep,), (256,), ...)`), `_ksg_cc_gpu.py:149` and `:153` (`(_THREADS,)` one thread per (column, point)), `_orthogonal_xi_gpu.py:196` (`(_THREADS,)`).
**What:** the shared-memory reduction kernels (`_ksg_cd_gpu.py:47` `red[256]`, `_orthogonal_xi_gpu.py:170-171`) genuinely need 256 and are justified. The `_ksg_cc_gpu` kernels (`kernel_radii`, `kernel_marginals`) and the bootstrap walk are one-thread-per-item grids; `_quantile_codes_gpu.py:131,241,286` and `_gpu_resident_rank_bin.py:196` already use `block_size_for`. CUDA.md section 10 asks for the occupancy helper.
**Fix:** switch `_ksg_cc_gpu` 149/153 to `block_size_for(kernel, work_items=n*p)`; keep the 256 only where a compile-time shared buffer forces it. Confirm the bootstrap walk's warp-multiple requirement before changing it (its `launch-ok` text says the block-wide scan needs a warp multiple).
**Test:** none: the finding was rejected (see the disposition: the occupancy helper was 2 percent slower), so the fixed launch width stays and no test pins a helper call.

### GPU-7 — Docstring contradicts the default of the free-VRAM floor  [P3]
- **Disposition**: DOC (docstring now names `_DEFAULT_MIN_FREE_MB` and its value 0; `test_fe_gpu_vram_min_free_default.py`)

**Where:** `src/mlframe/feature_selection/filters/_fe_gpu_vram.py:92` (`"""Absolute free-VRAM floor in MB from MLFRAME_FE_GPU_MIN_FREE_MB (default 1024)."""`) versus `:43` (`_DEFAULT_MIN_FREE_MB = 0`) and the comment `:40-42` (default 0, "never from a share of the card").
**What:** the code default is 0 MB; the docstring says 1024. The comment at `:40-42` documents the decision to use 0, so the docstring is the stale one.
**Fix:** change the docstring to "default 0". Do not change the value: the comment records a measured decline (43 MiB declined with 1063 MiB free).
**Test:** `test_min_free_mb_default_matches_constant` — assert `_min_free_mb() == _DEFAULT_MIN_FREE_MB` with the env unset.

### GPU-8 — Device routes decided by env-only switches or constants without a KTC entry  [P2, regime-dependent]
- **Disposition**: REJECTED (source read 2026-12-07; no new code). The premise that a default-off switch means an unmeasured device route is wrong for all four: each is a measured-and-rejected opt-in twin whose numbers sit beside it. `MLFRAME_FE_GPU_FUSED_GATE`: kernel 790 ms against 1130 ms but a strict-GPU xor3 fit did not move (165 s against 160 s). `MLFRAME_PERM_LABELS_DEVICE`: 0.59 s against 0.71 s at 1000000 rows x 48 permutations, too small to take device time from the scoring. `MLFRAME_SU_QUANTISE_GPU`: host 0.24 s against device 0.44 s at 100000 x 100, host 0.88 s against 1.25 s at 300000 x 100. `MLFRAME_HONEST_OJ_GPU_PRIVATE`: 0.92 s against 0.41 s per 64 permutations for the atomics. Per the standing rule a rejected variant stays as a non-default switch, so a KTC spec for it would only re-measure a known loss. The `MIN_NK` and `_MIN_N` constants are documented pre-sweep fallbacks behind the KTC choice, and the credit-fold and credit-stats `DEVICE_FALLBACK_ROWS = 10**12` carries its measurement (device 36.1 s against host 30.4 s on 10000 x 5). The proposed meta test (every device switch has a spec or an exemption) was not written: the exemption list would be these same four comments.

**Where:** `_batch_mi_noise_gate_fused.py:21` (`MLFRAME_FE_GPU_FUSED_GATE`, default "0"; its docstring says the fused gate measured 790 ms against 1130 ms but the fit did not move); `_family_maxt_gate.py:338` (`MLFRAME_PERM_LABELS_DEVICE`, default "0", with `_DEVICE_LABELS_MIN_ROWS`); `_cluster_hierarchy.py:261` (`MLFRAME_SU_QUANTISE_GPU`, default "0"); `_honest_oj_fused_gpu.py:326` (`MLFRAME_HONEST_OJ_GPU_PRIVATE`, default "0"); `_gpu_resident_pair_mi.py:151` and `:325` (`MLFRAME_FE_GPU_DISCRETIZE_MIN_NK` 2e6, `MLFRAME_FE_GPU_BINNING_MIN_NK` 1e6); `_fe_gpu_strict.py:96` (`_DEFAULT_AUTO_MIN_N = 100_000`); `_gpu_resident_shared.py:367` (`_GPU_RESIDENT_MIN_N = 50_000`).
**What:** the first five are on/off switches with no KTC spec in the file. The two `MIN_NK` values and the two `_MIN_N` constants decide a device route from a number. The `_gpu_resident_pair_mi` ones are documented as pre-sweep fallbacks (`_fe_gpu_pairs_mi_fallback_choice`), so they are acceptable if the KTC entry exists; the switches are not.
**Why it matters on this card:** a default-off switch means the device route never runs on the 4 GB host unless someone sets the env var, and the measured-win gate `_batch_mi_noise_gate_fused` is kept off on a wall-time argument that a KTC sweep over the gate's own axes would settle.
**Fix:** for each switch, either register a `TunerSpec` with the env var as the escape hatch (CUDA.md section 4), or document in the module that the switch is final. The constants need a KTC entry or a note that they are the sole route.
**Test:** none: the finding was rejected (see the disposition: each default-off switch is a measured-and-rejected opt-in twin), so no meta test of switch registration was written.
**Note:** `_unary_credit_folds_gpu.py:25` and `_unary_credit_stats_gpu.py:30` set `DEVICE_FALLBACK_ROWS = 10**12`, i.e. the fallback never picks the device. That is valid only if the KTC entry is always present; unverified.

### GPU-9 — Unmeasured small-n fallback thresholds in the bootstrap/KSG family  [P3]
- **Disposition**: DONE (partly). Tied counting sort: the crossover was measured (300 rounded columns, 10 resamples, min of 3, host / device seconds): 10000 rows 0.068 / 0.044, 20000 0.168 / 0.081, 30000 0.238 / 0.124, 50000 0.486 / 0.213, 100000 1.209 / 0.496. The device wins from 10000 rows, so `DEVICE_TIED_MIN_ROWS` went from 30000 to 10000 (`test_tied_fallback_floor_follows_the_measured_crossover`; the sweep still overrides it). The audit's claim of a single 100000-row measurement was wrong for the bootstrap walk: its comment records 30000 rows re-measured on 2026-11-01 (host 0.05 s, device 0.04 s), so `DEVICE_WALK_FALLBACK_ROWS` stays. `_ksg_cd_gpu.DEVICE_FALLBACK_ROWS` (20000) was not re-measured: FUTURE.

**Where:** `_bootstrap_rank_mi_gpu.py:366` (`DEVICE_WALK_FALLBACK_ROWS = 30_000`), `_bootstrap_rank_mi_tied_gpu.py:201` (`DEVICE_TIED_MIN_ROWS = 30_000`, comment at `:199-200` measured only at 100 000 rows: host 2.98 s, device 1.75 s), `_ksg_cd_gpu.py:39` (`DEVICE_FALLBACK_ROWS = 20_000`).
**What:** the fallback picks the device from these row counts before a sweep exists. The only recorded measurement is at 100 000 rows.
**Fix:** rely on the sweep (`_SPEC`) on first use; if the sweep is absent in production, the fallback is untested between 20 000 and 100 000 rows.
**Test:** `test_tied_fallback_floor_follows_the_measured_crossover` — the fallback floor equals the measured crossover (the sweep still overrides it).

### GPU-10 — Per-call `cp.asnumpy` of a redo block inside the column loop  [P3]
- **Disposition**: DONE. `mi_cd_columns_device` reads the redo sums of every block in one transfer after the loop (was one per block with redo columns); `mi_cd_columns_device_raw` reads the sums and redo flags of a block as one transfer (was two). `test_float32_pass_redo_columns_are_read_in_one_transfer` (scores equal the double-precision pass, 2 or 3 reads in total); the 9 existing KSG device tests pass. Follow-up 2026-12-07: both entry points now run their blocks through `run_column_blocks`, so an out-of-memory error inside a block is retried at half the width with the pools released; before, `mi_cd_columns_device_raw` gave every column to the host kernel after one error at the 740 MB slot limit (runs with that warning took 291 to 408 s against 247 to 251 s without it; the same fit moved 1 GB more in each direction). `test_out_of_memory_in_a_block_is_retried_narrower_not_handed_to_the_host`.

**Where:** `src/mlframe/feature_selection/filters/_ksg_cd_gpu.py:250-251` (`sums64, _ = _block_sums(...)`, `sum_m[c0 + redo_idx] = cp.asnumpy(sums64)`) inside `for c0, width, _redo in pending_redo`.
**What:** one sync per block that has redo columns, after the main loop already did its single D2H at `:241`.
**Fix:** collect the redo `sums64` into the same device buffer and read once after the loop.
**Test:** `test_float32_pass_redo_columns_are_read_in_one_transfer` — scores equal the double-precision pass, with a bounded number of reads in total.

## Proposed tests (beyond the per-finding ones)

- `test_device_argsort_stable_on_ties_all_paths` — one parametrized test over (packed, per-vector, batched) routes asserting identical orders on rounded float32 input.
- `test_no_raw_cupy_sort_outside_guard` — a meta test that greps the filter modules for `cp.argsort(` / `cp.sort(` outside `_device_sort_safe.py` and fails on new hits (CUDA.md rule).
- `test_device_switch_has_ktc_or_exemption` (GPU-8).

## Prior-wave findings touching the cluster

Not checked: the earlier wave dispositions were not read. Re-verify GPU-1 and GPU-3 against `audits/mrmr_audit_2026-09-14/` before filing.

## Verified-clean

- `_ksg_cd_gpu.py`: one D2H after the column loop (`:241`, flags packed with the sums); integer label tables; `{ACC}` double accumulator and per-block partial sums combined in fixed order (`:177`, `:81` of the kernel), so the result is reproducible. `ksg_psi_m_sums` loops are grid-stride with a guarded tail.
- `_orthogonal_xi_gpu.py`: `keys_buf` reused across column blocks (`:175`); `sums_dev` resident with one D2H (`:198`); `YSide` uploads the target tables once (`:120-124`).
- `_quantile_codes_gpu.py`: radix select (`_order_statistics_f32`, `:123-154`) replaces a sort; launch width from `block_size_for` (`:131`, `:241`, `:286`).
- `_device_sort_safe.py`: `sort_room` retries once after releasing the pool and re-raises a second OOM (`:192`); the pool lock serializes sort calls (`:10`).
- Float64 uses in `_gpu_resident_pair_mi.py:643-645, 700-703` and `_gpu_resident_discretize.py:96-107` carry a stated reason (host `bin_func` equivalence at numpy float64 width). Under the selection-equivalence rule they stay as they are; a float32 candidate would shift codes at bin edges. Not proposed for change.
- Kernel-level `__syncthreads` placement in `_ksg_cd_gpu` reduction (`:76-80`) is correct for a power-of-two block.

## Not covered

Coalescing and occupancy of every kernel (no ncu on Pascal; nvprof counters need an elevated shell). The 200-plus remaining modules, including `_fe_gpu_batch/`, `_gpu_strict_fe/`, and the `_gpu_resident_select_*` family. KTC registration correctness beyond the three specs read.
