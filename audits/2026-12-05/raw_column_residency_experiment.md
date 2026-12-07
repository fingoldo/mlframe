# Keeping the raw columns resident through one fit (100000 x 1000, default, GTX 1050 Ti)

Question: upload a block of raw columns once and run every kernel on it for the rest of the fit.

Measured with `fit_transfers.py` (H2D / D2H per calling site), selection [2, 3, 4] in every run.

| Run | H2D calls | H2D GB | D2H GB | Out-of-memory errors | Wall |
|---|---:|---:|---:|---:|---:|
| per-column uploads (before) | 27461 | 12.8 | 1.02 | 0 | 301 s (profiler run) |
| block uploads of the cache misses (`resident_operands`) | 15338 | 13.3 | 1.02 | 0 | 221 s |
| + entry cap 1500 (`MLFRAME_FE_RESIDENT_MAX_ENTRIES`) | 16392 | 12.5 | 1.38 | 2 | 239 s |
| + entry cap 1500, cache in its own pool (`MLFRAME_FE_RESIDENT_OWN_POOL=1`) | 18555 | 12.6 | 1.02 | 0 | 243 s |

* With the larger cap the 400 MB of columns sit in the stage pool (limit 562 MB) and the plug-in MI of quantile codes fails with an out-of-memory error and falls back to the host (D2H up 0.36 GB).
  With the cache allocated from a pool of its own the errors are gone.
* The bytes hardly move (13.3 to 12.6 GB): the big sites (ksg block sums, bootstrap rank walk, fleuret, partition edges and codes, unified gate, hermite heavy tail, the strict-resident MI of a stacked
  host matrix) build their host matrix from X afresh and call `cp.asarray` directly, so the operand cache is not asked. Keying them by content would cost as much as the upload: xxh3 over a strided
  400 KB column is about the price of copying it, and a 400 MB matrix uploads in 0.1 s (4 GB/s). Only a key by (frame, column name), plumbed from the FE entry to each site, removes those bytes.
* A stage-major reorder (all kernels on one block, then the next) does not exist as such: the families run in sequence on each other's outputs (selected set, candidates, codes), and some of the
  inputs are not raw (ksg works on the noised and scaled matrix, partition on codes).
* Wall differences between the rows are inside the run-to-run noise of about 15 s.

Kept: the block upload of cache misses (calls halved, in-call seconds 12.7 to 11.6). The entry cap and the own pool stay as opt-in switches, off by default.

## Frame store keyed by the identity of the column's memory (`_fe_frame_device_store`)

Tried next: `frame_columns` / `frame_matrix` / `mi_block` keep a view of the frame's column on the device in a pool of its own (15 % of the device memory) and serve it by (owner array, address, strides).
Wired into the heavy-tail prefill, `_top_mi_num_cols` and the blocked raw-MI floor of the unified gate. Result at 100000 x 1000 default: wall 277 s (221 s without), D2H 1.0 to 4.7 GB, H2D 12.5 GB (against 13.3),
selection [2, 3, 4]. The 400 MB the store keeps leaves the stage pools 1.2 to 1.7 GB free; `family_pass_batches_device` then declines and its 3.6 GB of code batches are copied to the host. The stages also work on their own
copies of the frame (subsample, cast), so a second frame object uploads its columns again. Off by default (`MLFRAME_FE_FRAME_STORE=1` switches it on), the sites stay wired and fall back to the host matrix.

## Does a smaller frame make the store pay? (`frame_store_ab.py`, same card, `fit_transfers.py ROWS COLS default`, store off vs `MLFRAME_FE_FRAME_STORE=1`)

| Frame | Store off: H2D / D2H | Store on: H2D / D2H | Difference | Selection |
|---|---|---|---|---|
| 100000 x 100 (40 MB) | 1469 / 297 MB | 1484 / 299 MB | H2D +15 MB | [2, 3, 4] both |
| 100000 x 250 (100 MB) | 2570 / 419 MB | 2637 / 412 MB | H2D +68 MB | [2, 4] both |
| 100000 x 500 (200 MB) | 4922 / 736 MB | 5115 / 736 MB | H2D +193 MB | [0, 2, 3, 4] both |

The store does not reduce the bytes at any of these sizes, so a switch on the size of the frame (or of the card) would have nothing to switch on: the three wired sites upload a column once either way, and the other
sites build their own host matrices (a subsample, a noised or scaled copy) that never hit the identity key. The walls agree within noise (the first pair's 83 s against 40 s is the cold numba cache of the first run).
A `MLFRAME_FE_FRAME_STORE=auto` that enabled the store from 8 GB of device memory was added and reverted for this reason. The store can pay only when more sites read the frame's columns through it.

## Store wired into the ksg, bootstrap, partition and baseline-MI sites (dcd9bd643)

Columns are keyed by (frame, column name): a host matrix built from a frame is registered with it (`register_matrix`), the sites read blocks of it through `upload_block` / `device_block`, and the row subsample of a fit carries the signature of its rows in `DataFrame.attrs`, so the copies each stage makes of it share one device copy under (rows signature, name). A trace of `frame_columns` at 100000 x 250 showed why the identity key had missed: the fit gathers one 30000-row subsample and hands every stage a shallow copy, and the stage frames grown by appended columns are concatenations with memory of their own.

| shape | store | wall | H2D | D2H | selection |
|---|---|---|---|---|---|
| 100000 x 250 (per-site run) | off | 56.5 s | 2538 MB | 412 MB | [2, 4] |
| 100000 x 250 | on | 54.3 s | 2350 MB | 412 MB | [2, 4] |
| 100000 x 1000 (`frame_store_ab.py`, off first) | off | 204.7 s | 9614 MB | 872 MB | [2, 3, 4] |
| 100000 x 1000 | on | 193.7 s | 8975 MB | 844 MB | [2, 3, 4] |

The earlier 400 MB store at 100000 x 1000 cost 56 s (277 s against 221 s); now the wall is level with the off side, the order of the two runs (off first, cold caches) is worth up to 30 s of noise at this size, so no wall win is claimed. The H2D saving is 638 MB, about 0.1 s of bus time.

Further A/B with the sites wired (`frame_store_ab.py`, off first): 100000 x 100 wall 40.2 / 40.6 s, H2D 1437 -> 1322 MB; 20000 x 1000 wall 148.3 / 138.0 s, H2D 5040 -> 4394 MB; the store never lost on wall and saved 7 to 13 percent of the bytes. It is therefore on by default for frames that fit its budget (15 percent of the device memory; `frame_fits`), `MLFRAME_FE_FRAME_STORE=0` switches it off, `1` forces it for any size. Default fit at 100000 x 1000: H2D 8575 MB against 9614 MB off, D2H 843 MB, wall 212.6 s against 185.6 to 204.7 s off (the run-to-run spread at this size is of that order), selection [2, 3, 4] in both.

## Later steps at 100000 x 1000 (default fit)

H2D / D2H in MB, selection [2, 3, 4] unchanged at every step: store + tied ranks + device Gram 8498 / 843; k-fold 8262; modular codes 7902; engineered KSG columns kept out of the store (one-shot columns pushed the raw ones out of the budget, which uploaded them again) 7500; operand cache takes its missing columns from the store (same device array, one copy) 6951; JMIM candidate codes uploaded once for all reference chunks 6410; column scan reads the tagged subsample columns from the store 6170 / 839.

A profile with `FIT_TRANSFERS_FORWARD=_quantile_codes_gpu` reads 10070 MB: the wrapper changes the routing of the pair binning, so it is a different run, not the fit's number.

Further steps, same selection: pre-transform, greedy candidate and extra-basis blocks 5810; univariate routing and adaptive-degree blocks 5570; parity scan and grouped qbin MI (about 0 MB each at the site); the copula store path took the host-resident verdict when the device-resident one has no measurement (a raw block of 120 MB was uploaded in some runs) 5571 / 843. The frame store itself holds 567 MB at the end of a fit (frame 400, subsample 120, 47 of other full-height columns) against its 600 MB budget, and its first fills are the whole `frame_columns` traffic: the remaining sites are host-born matrices (the 30000 x 2000 basis expansion read by five scorers, 240 MB each) and host dense ranks.

### Tried and reverted: the basis expansion tagged and registered in the store

The expansion the basis memo hands to every orthogonal scorer is the same 30000 x 2000 matrix (240 MB) uploaded by the KSG, bootstrap and k-fold scorers each. Tagging it by the memo key (`attrs`) and registering it with the store so the second and third scorer read the first's device columns gave H2D 7541 MB and D2H 1201 MB against 6170 / 839 MB: the 240 MB beside the 400 MB frame and the 120 MB subsample exceeds the 600 MB budget, the raw columns were evicted and uploaded again (`frame_columns` 567 -> 1207 MB), and the smaller free VRAM moved the pair binning to the path that uploads its candidate matrix (`gpu_discretize_codes_host` 0 -> 1449 MB). Without a larger budget (more VRAM load) or the expansion built on the device, sharing it through the store loses.

## Quantile codes of registered matrices (2026-12-06)

`quantile_bin_batched` coded the jmim candidate matrices (30000 x 2000 engineered cells, 30000 x 1000 raw/support columns, float32) by transposing them on the host and uploading the transpose: 360 MB.
`_bin_columns` now records the matrix with the frame store (`register_matrix` for a frame's own columns, `register_cells` for an expansion of `raw_X`), and `_full_edge_codes` asks
`quantile_codes_stored_columns` first: each block of at most 256 columns comes from the store (or is built from the stored raw columns) and goes through the resident radix coder.
100000 x 1000 default: H2D 4490 -> 4130 MB, D2H 847 MB, selection [2, 3, 4], wall 204 s, out-of-memory messages unchanged (2). The float64 matrices of the three-gate scorer take the host kernel and never crossed the bus.
Codes of engineered cells are computed from the device-built cells, which differ from the host cells by float32 rounding (about 3e-5): a value within that of a bin edge can change bin (test bound: under 0.1% of cells).

`quantile_bin_columns` (the cmim binner) takes the same route: `_qbin_stored_columns` bins the columns of a registered matrix from their device copies in chunks sized by `first_block`, falling back to the host block when a column is not stored or not finite.
`_shared_quantile_codes` registers the support columns and the engineered cells. 100000 x 1000 default: H2D 4130 -> 3890 MB, D2H 849 MB, selection [2, 3, 4], wall 203 s, out-of-memory messages unchanged (2).

Reverted attempt (2026-12-06): `register_matrix` of the raw matrix of `_conditional_gate_fe._rank_and_prune` (the last unregistered caller of `resident_raw_baseline_mi`). The 214 MB upload at `_resident_raw_mi:154` left the list, but the
store took 120 MB more of first fills for those columns (`frame_columns` 567 -> 687 MB) and the total H2D stayed 3911 against 3890 MB, with 120 MB more of device memory held by the store: no gain, not kept.

Tied-column dense ranks and rounding/digit cells (2026-12-06): `tied_replicate_mi_stream` took the host dense ranks of each block (`dense_ranks_f32`) and uploaded them (uint8). With `source` (the registered float32 matrix) the ranks are
made on the device from the stored columns (`device_dense_ranks`: argsort, running count of value changes, scatter; equal to the host kernel including -0.0 and the level counts), and a block the store does not
serve takes the host ranks as before. The rounding and digit columns of the numeric decomposition (`{src}__round_0p1`, `{src}__digit_2`, the matrices of those tied scorers) are rebuilt on the device by
`_fe_cells_device` too (`_elementwise`). 100000 x 1000 default: H2D 3890 -> 3554 MB, D2H 865 MB, selection [2, 3, 4], out-of-memory messages unchanged (2).

Wall regression found and fixed (2026-12-06): the first form of `_build_elementwise` made the rounding and digit cells column by column (about ten small launches per column, 11 s of `cells_block` in a fit) and the wall of 100000 x 1000 went from 203-209 s to 240-258 s. The cells of one (kind, parameter) are now made in one launch set over all their columns: `cells_block` 15.8 -> 6.1 s, wall back to 207 s (two plain runs), H2D 3554 MB.

`_pair_admission_batch._resident_codes` (2026-12-06) uploads only the columns the blocks read (anchors and candidates, through `_ResidentColumns`) instead of the whole code matrix: 223 -> 202 MB, H2D 3554 -> 3532 MB, wall 206 s; most columns are read, so the gain is small. Sharing the matrix between the admission and the relaxation pass would hold 111 MB more of VRAM and is not done.

`_pairwise_modular_fe._mi_columns` (2026-12-06): the stacked block of each batch MI call is registered with the frame store (`register_matrix(mat, X, block)`); the row-argmax and conditional-gate scans and the other callers read their columns from the stored copies. 100000 x 1000 default: H2D 3532 -> 3412 MB, `frame_columns` unchanged (567 MB), selection [2, 3, 4], wall 209 s, out-of-memory messages unchanged (2).

Gate prune, second attempt (2026-12-06): `_rank_and_prune` registers its raw matrix AND takes the device matrix of its resident gate rank from `device_block` first (the first attempt registered only, and the second upload at the gate rank still came from the operand cache). With both, the store holds the 1000 subsample columns once (`frame_columns` 567 -> 687 MB) and the baseline MI (214 MB) and the gate matrix (97 MB) leave the list: H2D 3412 -> 3317 MB, D2H calls 17390 -> 11362 (scalar syncs 7217 -> 5221), wall 201 s, out-of-memory messages 2 -> 0, selection [2, 3, 4].

Gate prune through the store REVERTED (2026-12-06): `ac07de335` held 120 MB more of the card in the store (`frame_columns` 687 MB). With about 1.06 GB free at the pair stage that was enough for a single refusal (`GPU path declined for lack of free VRAM: 1061 MiB free, 1024 MiB cushion required`, the extval materialise) to start the shared out-of-memory cooldown, after which the fused pair materialise declined and the chunks were built on the host and uploaded (`gpu_discretize_codes_host` 2.9 to 16.8 GB of H2D, 3 of 5 runs). Without it, 3 of 3 runs gave 3409, 3411 and 3412 MB. Lesson: this fit sits about 100 MB above the cushion at the pair stage; a persistent addition to the store flips the route, so a change must lower the held footprint or leave it unchanged.

`_null_max_perm_gpu._permuted_labels` (2026-12-06): the permutations crossed the bus as 4-byte row ids that the device used to gather the byte labels. The labels (n bytes) are read back once and gathered on the host, so a block of permuted labels goes up as bytes: 82.7 -> 20.7 MB, H2D 3412 -> 3350 MB, two runs 3349.9 and 3350.2 MB, no route change, VRAM held lower.

`_orth_dedup._pc_corr_cupy` tiled path (2026-12-06): a block deduped against itself (`Q is R`) uploaded its row tiles twice, as the right-hand tiles and again as the left-hand tiles. The left tile is now the resident right tile, so each tile crosses the bus once and the card holds one fewer tile. H2D 3350 -> 3231 MB, D2H 866 MB, selection [2, 3, 4].
Run noise seen the same day: with 913 to 1003 MiB free at the extval stage (the display and other programs take 550 to 680 MiB) a fit refuses one dispatch against the 1024 MiB cushion and takes the host-chunk route (H2D 5.3 to 9 GB); the same code returns to 3.2 to 3.35 GB on the next run. The flip is not caused by a transfer change; repeat a run that shows `gpu_discretize_codes_host` in the top list.
Blocked, recorded: `_gain_stats_codes_gpu._codes_of_block` (80 MB) reads columns of `X.iloc[train]` rows of a fresh frame, which the store does not key; the code-matrix family (`_dcd_pair_su_gpu`, `_cmi_resident_cache`, `_device_blocks`, `_fe_batched_mi`, pair MI, pair admission, 60 to 200 MB each) shares no device cache without more VRAM.
Checked and left (2026-12-06, 100000 x 1000 default, H2D 3231 / D2H 866 MB): `batch_pair_usability_corr_gpu` (153 MB: the pair-scan operand rows are host-evaluated engineered operands of a subsample, stacked per group, not raw columns); `quantile_order_stats_device:112` D2H (109 MB: the int8 codes the host matrix is meant to hold); `_gpu_resident_extval._resident_operands_of` (121 MB: external columns the store does not hold); `_orth_dedup` right-hand tiles (120 MB: row-centred host copies, a first upload). Each needs either a host-born input moved onto the device (a larger redesign) or a persistent device copy, which the 100 MB VRAM margin at the pair stage does not allow.
Not done (2026-12-06): `bases_ktc.fourier_eval_auto` / `bases_twin_gpu.fourier_eval_dev` (90.8 MB H2D and 90.8 MB D2H over 236 calls). The per-degree loops of `_orthogonal_univariate_fe` send the same axis `z` once per degree, so a one-slot device memo of the last `z` would save about 45 MB of H2D, but the device placement is chosen by the kernel-tuning sweep, which repeats one input: a memo inside the device callable would make the device look faster than a real mixed workload and bias the stored choice. 1.4% of H2D is not worth that.

Fourier axis memo REVERTED (2026-12-06): `column_entry(prepare_device=one_slot_device_input())` kept the device copy of the last axis in the dispatcher only (the sweep still timed the plain upload, tested). Two runs: H2D 3230.5 / 3230.4 MB, the Fourier site unchanged (90.8 MB, 236 calls). A trace of the 236 calls: 174 distinct axes, 0 consecutive repeats, 4 threads (the degree loops of `_evaluate_basis_column` run in worker threads, so the calls of one axis are interleaved with other columns'), 175 calls from `_evaluate_basis_column` and 61 from `_eval_orth_basis_column`. Even a memo that held every axis would save the 62 repeated calls, about 24 MB (0.7% of H2D), and the D2H of 90.8 MB stays. Not kept.

Modular family test on the device whatever its size (2026-12-06, 100000 x 500): `_hybrid_modular_fe_gate_first` took the device family test (`family_flags_modular_device`, codes generated, packed and scored on the card) only for a family above a fixed 256 MiB of codes; a smaller one (500 columns: 225 MB) was coded on the device, copied to the host (D2H 225 MB), stacked, and uploaded again into the gate (H2D 129 MB). The device test is now taken whenever it applies; the fixed `_STREAM_FAMILY_BYTES` / `_STREAM_GROUP_BYTES` are computed from the free host RAM (`_stream_family_limit`, `_stream_group_bytes`) and apply to the host fallback only. A device family test that does not apply is logged at WARNING. 100000 x 500: H2D 2011 -> 1891 MB, D2H 747 -> 522 MB (twice); 100000 x 1000 unchanged at 3230 MB (that family was already on the device), selection unchanged in both. Winners and scores equal to the host-buffer pipeline (test). Wall: the fit walls of the day vary 119 to 208 s at 500 columns with the same code (stages that do not touch this path, such as binned_numeric_agg, doubled in the slow run), and an in-process alternation of the two modular paths gave 11.3, 11.5, 14.8 s (device) against 4.0, 13.3, 15.3 s (host buffer): no difference that survives the noise.
GPU utilisation (`fit_transfers.py` now prints `GPU_UTIL`): 100000 x 500 mean 38 to 40 %, 100000 x 1000 mean 42 %; the slow 500 run had 23 % and 43 % of samples idle.

Fixed size thresholds replaced by sizes computed from the memory free now (2026-12-06, audit of `filters/` by constant name: 28 purely fixed, 10 already combined with a room, 8 judgement calls; the first pass): the device family gate's upload cap (`_UPLOAD_MAX_BYTES` 256 MiB) is a quarter of the calling pool's room (`_upload_limit_bytes`) and a family over it logs a WARNING before the host gate runs; the raw `memGetInfo` reads of the family gate and the bit-set gate are `device_room(cp)` (the room under the stage's own pool, not the device-wide free memory); the 64 MiB staging blocks of the frame store and the resident operand upload, and the 64 MiB widen-on-device cap, are `staging_block_bytes(cp, cap)` (the cap, or a sixteenth of the pool's room when that is less). 100000 x 500: H2D 1891, D2H 522 MB (unchanged); 100000 x 1000: H2D 3228, D2H 866 MB, selection unchanged, no route change.

Fixed size thresholds, passes 2 and 3 (2026-12-06): device block sizes follow the pool's room (`pool_column_block`, `device_room`): the pair-combo candidate batch of `_usability_njit_pool` (768 MiB ceiling, three live copies, a quarter of the room), the wavelet leg block (a third of the room), the permutation-null tiles of the order-1 and pair floors (`_tile_cell_budget` on `pool_room_bytes`). Host caches take a share of the RAM free now, at most their old cap (`host_share_bytes`): permutation-block cache of the family gate (a tenth), basis memo (a tenth), null-binner table (a quarter), the CMI F-order copy (a quarter). 100000 x 500: H2D 1892, D2H 551 MB (522 before, smaller blocks), selection unchanged; 100000 x 1000: H2D 3227, D2H 861 MB, selection unchanged, no route change. Still fixed from the audit (group A, not yet done): the host eager-materialise ceilings (`FE_EAGER_MATERIALIZE_MAX_BYTES`, `_NULLABLE_DENSIFY_EAGER_MAX_BYTES`, the dedup scan's rank buffers), the 256 MiB host blocks of the discretization dataset and several column scans, the small device block constants, and the judgement calls (group C).

Placement ledger (2026-12-06, `_fe_placement_ledger.py`; `fit_transfers.py` prints it as `PLACEMENT site action events MB`): the frame store and the resident-operand cache record what they place, evict and upload again after an eviction; a refusal and a re-upload log a throttled WARNING. First map, `default` mode: at 100000 x 500 the resident-operand cache evicted 699 MB and uploaded 388 MB of it again (20 % of the 1891 MB H2D); at 100000 x 1000 it uploaded 931 MB again (29 % of 3227 MB). The cause was the entry count (192), not the bytes.

Resident-operand growth past the entry count (2026-12-06, `_fe_resident_operands._may_grow`): past its usual count the cache keeps an operand only while the card has the operand plus an eighth of its memory free above the VRAM cushion (`fe_gpu_has_vram_cushion(sizing=True)`), else it evicts the coldest as before and the ledger logs a `refused` warning. Measured (same machine, wall is noise here, judge by transfers): 100000 x 500 H2D 1891 -> 1752 MB, re-upload after eviction 388 -> 2.3 MB, D2H 551 MB, selection [0, 2, 3, 4]; 100000 x 1000 H2D 3227 -> 2905 MB, re-upload 931 -> 2.7 MB, D2H 861 MB, selection [2, 3, 4], no route flip to the host-chunk path (5 refused growths, 0.7 MB). Wall 154 -> 189 s and 242 -> 275 s in these single runs, within the 119 to 208 s spread seen at 500 columns with identical code; GPU utilisation mean 28 -> 32 % and 39 -> 41 %.

Code-matrix sharing (2026-12-06, `_fe_resident_operands.resident_if_room`): the host byte matrices the pair stage uploads, the padded feature-major bytes of `launch_pairs_binary` and of the conditional max-T gate (same bytes, 100000 divisible by both row alignments) and the pair-admission code columns, go through the resident cache while the card has the matrix plus a quarter of its memory free above the cushion (else a private upload, ledger `refused`). 100000 x 500: H2D 1752 -> 1651 MB, D2H 517 to 551 MB, selection [0, 2, 3, 4]; 100000 x 1000: H2D 2905 -> 2708 MB, D2H 861 MB, selection [2, 3, 4].

Latent fragility found and fixed while measuring this: at 100000 x 1000 the two held matrices (100 MB each) made the device family gate fall to the host gate (D2H 861 -> 3000 to 4100 MB, wall +60 s) with only an INFO line ("bit sets do not fit the card", now WARNING). The cause was not the 200 MB itself: `_ChunkedFamily` chose the block width from `device_room` / 3 and `_FamilyOnDevice` re-checked the same bound at construction, so a card that lost even a few bytes between the two refused a full-width block and the whole gate left the device. A block that no longer fits is now scored as two halves from the same permutation stream (`_each_fitting`, WARNING `a block of N columns no longer fits the card`); the answer equals the whole block's (test_family_maxt_chunked_device.py). The same external-noise route flips noted earlier (913 to 1003 MiB free) were this mechanism.

Test-isolation finding, FIXED (2026-12-06): `pytest tests/feature_selection -k "test_pair_mi_perm_cuda ..."` fails the GPU pair-MI tests (`pair_mi_perm_matrix_cuda` returns None: 4 + 63 + 2 + 3 + 2 in the targeted selection) whenever the whole directory is COLLECTED, and passes when the same files run on their own. Reproduced on commit 956655a2d, before today's cache changes, so it is a collection-time side effect of some module under `tests/feature_selection` (no `MLFRAME*` / `CUDA*` variable changes during collection), not of the placement work.

Cause and fix: benchmark modules under `_benchmarks/` hide the GPU at import (`os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")`), and `test_bench_rfecv_empty_selection_is_chance.py` / `test_fs_hybrid_flip_needs_positive_mean.py` import one at collection, so the whole process ran with `gpu_globally_disabled()` true (found with a collection-time watcher that prints the state after each collected module). `tests/conftest.py` now puts `CUDA_VISIBLE_DEVICES` and `MLFRAME_DISABLE_GPU` back to their start values at the end of collection; the 106 GPU tests that failed in a directory run pass.

Pair-admission and feature-major pair-MI share one int8 code matrix (2026-12-06): `_resident_codes` keeps the whole byte matrix resident when the card has the room (`can_keep_resident`) and gathers its columns on the device, and `_batch_pair_mi_cuda_fm._launch_pairs` reads the same resident array as uint8 (a device view of the same bits), so the second 100 MB upload (x 1000) disappears. 100000 x 500 H2D 1651 -> 1600 MB, 100000 x 1000 2708 -> 2607 MB, D2H 517 / 861 MB, selections unchanged.

Fixed thresholds, pass 4 (2026-12-06): the device twins' `_BLOCK_BYTES` constants (256 MiB) are already caps under `item_blocks`, which also takes a fifth of `device_room`; left as they are. Two were pure constants and now follow the memory free: `_cmim_min_gpu.candidate_block_width` (host block, a sixteenth of the RAM free now up to 256 MiB, `host_share_bytes`) and the device sort block of `_quantile_radix_twin_gpu` (up to 256 MiB, at most a fifth of `device_room`).

Fixed later the same day: `test_mdlp_edges_do_not_change[tied]` failed because the numpy fallback of `supervised_binning._sorted_by_x` used the default (unstable) `np.argsort`, whose tie order is arbitrary, while the radix route keeps input order; the validated split's permutation null reads the labels in that order, so the edges depended on the route (10 against 7 edges). The fallback now sorts stably, and `sort_xy` maps -0.0 to +0.0 before the radix keys (the keys put -0.0 first, which broke the tie order inside the zero group). Also restored `_SPEC` of `_unary_credit_stats_gpu` (removed in 21004a260 while its chooser still reads it: every single-column credit call logged an AttributeError and fell to the host).

## Pair-pool floor: maxima reduced on the device (2026-12-06)

`_pooled_shuffle_maxima` read the whole `(K, n_pairs)` float64 MI matrix of `pair_mi_perm_matrix_cuda` back to the host only to take `max(MI - mm_bias)` per shuffle. `pair_mi_perm_matrix_cuda(..., maxima_only=True, pair_bias=...)` now takes that maximum on the device (per kb group in the binary kernel, per pair block in the streamed path) and K numbers cross the bus. The subtraction is the host's float64 difference and the maximum is exact, so the floor is unchanged.
100000 x 1000: D2H 861 -> 759 MB (the 101 MB site `launch_pairs_binary:476` is gone), selection [2, 3, 4] unchanged, H2D unchanged.

## Column-major padded code bytes derived on the card (2026-12-06)

The pair maxT floor kernel reads the code matrix as padded column-major bytes (`gather_columns_cm`), the pair-MI kernel as the row-major matrix itself; both are about 100 MB at 100000 x 1000 and each crossed the bus. `resident_if_room(arr, role, derive=...)` now builds the padded form on the card from the resident row-major matrix (`resident_cached`, blocks of about 64 MB of gathered columns) and stores it under the content key of the host padded array, so the conditional max-T gate still finds it there. The host gather stays (it is the key and the fallback).
H2D 100000 x 1000: 2611 -> 2510 MB, 100000 x 500: 1600 -> 1549 MB; selection unchanged; ledger line `derived_on_device`.

## Survey of the remaining sites (2026-12-06, 100000 x 1000)

D2H 759 MB: engineered basis cells for the host frame (`_block_cells`, 240 MB), int8 code matrices kept on the host (`quantile_order_stats_device`, `quantile_codes_resident_f32`, 109 + 90 MB), the Fourier cells (`fourier_eval_auto`, 91 MB, the host/device choice is the tuning cache's). H2D 2510 MB: the raw frame (567 MB), host-built operand matrices (usability 153 MB, external factors 121 MB, dedup tiles 120 MB). Each is a host-born input or an output the host keeps; a smaller number needs the consumer on the card, not a cheaper copy.

## Repeated-upload report and a rejected sharing attempt (2026-12-06)

`fit_transfers.py` now hashes every host array of at least 8 MB that goes up and prints `REPEATED_H2D`: the arrays uploaded more than once and the sites that did it. At 100000 x 1000 the repeats were small (83 MB over four arrays): the 33.5 MB code-matrix subset (`_dcd_pair_su_gpu._resident_codes` and `_cmi_resident_cache._widen_on_device`) and the candidate blocks (`upload_block` fallback and `_null_max_strict_gpu`, 25 + 12 + 12 MB).

Attempt (rejected, not kept): both pairs went through `resident_if_room` (the code matrix as it is, `upload_block`'s fallback block). Result at 100000 x 1000: H2D 2510 -> 2788 MB, `resident_operands refused` 26 events / 740 MB. The new resident entries took the room the sharing reserve asks for, so the 100 MB whole code matrix was refused (uploaded twice for the pair-admission pass) and the padded form could not be derived from it (a third 100 MB upload for the conditional max-T gate). A cache entry is worth its bytes only if it is the larger repeat: with the card this full, the 100 MB matrix has to win the room over 25-33 MB blocks. The benefit-per-byte placement budget (`audits/2026-12-06/placement_budget_design.md`) is the way to decide that; first-come entries are not.

## Pressure valve of the VRAM cushion check, and the gate-prune registration retried (2026-12-06)

The reverted attempts of the day (gate prune and basis expansion through the frame store) failed not at the moment of the upload but later: a persistent cache entry took the 100 MB the pair stage keeps above the cushion, one dispatch was refused and the route moved to the host. A gate on the free memory at the time of the upload cannot see that. `fe_gpu_has_vram_cushion` (not a sizing probe) now asks the registered caches (`register_pressure_release`: the resident operands, then the frame store) to give back the missing bytes before it declines; the pools' idle blocks go back to the device and the answer is read again. A cache entry is then a bet that costs nothing when the card is needed elsewhere (a later re-upload shows as `reupload_after_evict`).
Gate prune retried with the valve (`_rank_and_prune` registers its raw matrix and reads the gate matrix from `device_block`): 100000 x 1000 H2D 2510 -> 2630 MB (`frame_columns` 567 -> 687 MB), D2H calls and scalar syncs unchanged, selection [2, 3, 4]. The other changes of the day already removed the uploads it saved, so it only adds 120 MB; not kept. The valve did not fire in these runs (the fit has the room now).
Wall at 100000 x 1000 with the same code: 214.8, 215.1, 218.5, 218.5 s on a quiet machine; 278 to 283 s when other processes take the cores (the stage report prints `idle before: cpu 3.7/8 cores idle, RAM free 4.7 GB` in the slow runs against 4.3 to 5.1 and 6.3 GB in the fast ones). Judge by transfers and by the stage walls, not by the single total.

## 2026-12-06: memory gates start from the bytes needed, not from a share of the card

Every yes/no memory gate (upload fits, scratch fits, resident block fits) compares `with_margin(need) = need * 1.10 + 5 MB` with the absolute free room (`_device_budget`). Column-block sizing sites use
`fit_items(room, per_item, n_items, slack=...)`: `slack` is the factor for temporaries the per-item figure does not list (sort scratch, packing expressions), set per site to the width that ran before
(0.25 share = 4.0, 0.3 = 3.4, 0.2 = 5.0, 0.5 = 2.0). Removing the shares without the slack made the KSG packed-key sort and the bootstrap walk ask 106 to 350 MB beyond the pool limit (thrust abort at
100000 x 500). After: 100000 x 500 H2D 1462 MB / D2H 492 MB, 108 s, no out-of-memory fallbacks, selection [0, 2, 3, 4]; 100000 x 1000 H2D 2602 / D2H 764, 215 s, selection [2, 3, 4].
Pre-existing failures at HEAD (not touched here): test_mdlp_gpu_presort bit_for_bit[2,5], test_regression_mdlp_oos_validated_duplicate_rows, test_cuda_kernels_offline_per_arch, xgb dmatrix shim, 1k-LOC meta for three modules.

### 2026-12-06: what is left at 100000 x 500 (H2D 1462 MB, D2H 492 MB, REPEATED_H2D 0)

No array of 8 MB or more is uploaded twice. Every remaining site is a host-born input (raw frame 298 MB, usability operands 78 MB, external factors 61 MB, dedup tile 60 MB) or a host-kept output
returned to a host consumer (basis cells `_block_cells` 120 MB, `decompose_columns_gpu` 89 MB, int8 codes of `quantile_order_stats_device` 57 MB). Cutting the second group needs the consumer to take
device columns (a lazy host copy on the candidate dict of `generate_univariate_basis_features`), not a change at the transfer site; the first group needs the frame to be born on the device.

## 2026-12-06 ledger read at 100000 x 500 (default)

H2D 1459.8 MB (2.2 s in call), D2H 491.6 MB (20.3 s in call), 108 s fit.

- `_block_cells` D2H 120 MB: 0.13 s. No stage re-uploads these cells (the dedup tile of 60 MB is built from the SOURCE columns, `_dedup_collinear_source_cols(X, ...)`), so a device-born frame would save only that 0.13 s. Closed as an accepted floor, not worth an API change.
- The seconds of D2H are device waits, not copies: `_pairs_analytic_gpu:_fused_observed_mi_and_bins:314` 3.25 s over 433 calls (3.9 MB; one fused copy per pair already), `_pair_mi_perm_cuda_bin:launch_pairs_binary:511` 2.03 s (1 call), `_gpu_resident_extval:gpu_materialise_extval_codes_host:181` 1.68 s (265 calls). Fewer bytes do not shorten them; pipelining the per-pair gate across pairs (`_pairs_dispatch.py:326`) is the lever, and GPU idle share is 36.9 % (mean util 34.4 %).

## 2026-12-06 stage sampler at 100000 x 100, two runs that disagree

First run: `honest_null_columns_device` 15.6 s at 9.6 % GPU busy, GPU below 10 % for 45 % of the time, 21.2 s of the main thread in `run_stages_concurrently`. The repeat (same command, `SS_FOCUS=honest_null_columns_device`, WALL 39.5 s): the same stage 1.0 to 1.4 s at 34 % GPU busy, GPU below 10 % for 20 % of the time, GPU busy mean 32.8 %.
The 15.6 s did not reproduce, so the conclusion drawn from it (that the honest-null host build is the wall) is withdrawn; a single sampler run is not evidence here. The per-pair analytic gate is 0.6 s in both. What stays: bytes of transfer are not the wall, and the idle GPU share varies between runs (20 to 45 %) with the stage mix of the concurrent scheduler. A repeat of at least three runs per size is needed before any stage is called the lever.

Three further runs of the same command (sequential, nothing beside them): WALL 38.1, 38.1, 39.0 s (the repeat above: 39.5 s; the 61.0 s run is an outlier, probably contended). GPU busy mean 32.0-32.1 %, below 10 % for 22-23 % of the time, pool peak 2.70-2.96 GB. Stage self-time is stable: `_fit_body_run_fit_impl` 13.8-14.2 s (28 % GPU), `_fe_stage_cascade_early_a_part1` 8.2-9.0 s (40-41 % GPU), `honest_null_columns_device` 1.2-1.4 s, `generate_extra_basis_features` 1.0-1.2 s. The two big frames are where the main thread sits while stage threads work, so the next measurement is per stage thread, not per main-thread frame.
