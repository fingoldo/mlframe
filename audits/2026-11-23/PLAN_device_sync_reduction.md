# PLAN: fewer blocking device reads in the 100000 x 100 fit (owner target: 14210 calls -> about 142)

Measured 2026-11-30 (all_families_wall 100000 100, cupy asnumpy / Stream.synchronize wrapped; the stream-sync lines duplicate asnumpy because `.get()` synchronises, so the real blocked time is about 16-19 thread-seconds, not 33-38):

| site | calls | blocked s |
|---|---|---|
| _hermite_fe_mi._plugin_mi_classif_batch_cuda_resident (callers: _binned_numeric_agg_resident, _extra_fe_families_dispersion_resident, _fe_gpu_batch._executor) | 519 | 5.1 |
| _pairs_analytic_gpu._fused_observed_mi_and_bins (one per analytic-gate dispatch) | 1535 | 1.2 (sync part) |
| gpu_materialise_extval_codes_host (one per base x external-factor set) | 1379 | 1.2 (sync part) |
| cmi_joint_entropies_gpu | 429 | 2.7-3.1 |
| abs_corr_tiled | 264 | 2.2 |
| _gpu_route_bases_batched | 248 | 1.9 |
| gpu_discretize_codes_host | 156 | 2.2 |

Ruled out by measurement: one shared default stream (CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1: 42.3 / 41.9 s against 40.4 / 39.9 s); early_a beside the other cascades (38.5 / 37.3 against 36.6 / 38.7 s).

Why the call count is high: every site already works on a column block, the count is set by the callers (one call per family chunk per stage, one per pair for the analytic gate and the family gate), and each call returns a host array that the caller uses at once.

Steps, each with an A/B on all_families_wall (alternating pairs) and an equality check of the selected features:
1. Analytic gate of a chunk: `_dispatch_batch_mi_with_noise_gate` is called per batch of candidates; join the batches of one chunk (several pairs) into one `resident_analytic_gate` call and one D2H, hand the slices back in pair order.
2. Per-pair family gate: split `_score_one_pair` into "launch the gates of the pairs of a chunk" and "apply the verdicts in pair order" (the apply step reads only host numbers).
3. extval materialisation: one launch for every (base, factor set) of a round, one read.
4. Families that call `_plugin_mi_classif_batch_cuda_resident` once per chunk: return the device vector and read at the end of the family's chunk loop (device result plus event), one read per family.
5. Only if 1-4 leave the count above a few thousand: a cross-thread coalescer that joins the pending MI requests of concurrently running stages into one launch (needs its own design: the pair-worker threads hung on a shared card before).

Expected: steps 1-3 remove about 3000-3500 of the 14200 calls; the remaining reduction needs steps 4-5. The target of 142 is a result of all five, not of one change.

## Step 1 done 2026-11-30 (found by attributing the analytic-gate dispatches to their callers)
2679 of the 2729 resident analytic-gate dispatches of a 100000 x 100 fit came from the external-validation emission (`_pairs_emit_extval`), with 9 columns each (one external factor times the 9 ops): the chunk of external factors was sized by the HOST RAM budget (13, 6 or 1 factors of 106) although the resident path builds the candidates on the card. `_device_extval_chunk` sizes the batch by free VRAM (all factors when they fit); a device refusal returns to host-sized pieces. Result: 2729 -> 100 dispatches (the same 124212 columns), the selected features identical to the old chunking, the instrumented bench wall 63.0 -> 53.9 s (the plain bench 37-42 -> 36.5 / 36.6 s, inside the host noise). Next in the plan: the per-pair family gate (apply_pair_family_gate_from_state) and gpu_materialise_extval_codes_host calls.

## After step 1: remaining sites by family (2026-11-30, callers attributed past the shared MI helpers; sync calls 14857 -> 12029, the totals count asnumpy and its Stream.synchronize both)
_mi_greedy_cmi_fe_gpu._cmi_from_binned_cupy 417 + 222 calls 3.1 s (the per-candidate CMI fallback of `_fe_cmi_redundancy_gate` for the candidates that the round-batched CMI does not cover: the analytic-null applicability test fails, so they take the per-candidate CMI and permutation null), abs_corr_tiled 264 calls 1.6 s, _gpu_route_bases_batched 256 calls 1.2 s, _orth_mi_backends._strict_resident_mi 182 calls 0.9 s, best_existing_op_mi_resident 80 calls 0.8 s, leg_code_matrices 135 calls 0.7 s, _plugin_mi_classif_batch_rank_block 99 calls 0.7 s. Next target: why the round-batched CMI of the redundancy gate leaves candidates to the per-candidate path (count the candidates per round that miss `_round_cmi` and the reason: the cell-count rule of the analytic null at the small n of the pair stage, or a failed batch).

## Step 4, first family done 2026-11-30: basis routing (`_gpu_route_bases_batched` and `abs_corr_tiled`)
`abs_corr_tiled` now finishes on the device (chunk sums in one reduction, |corr| and the degenerate rule on the card, `syy` a 0-d device scalar: the earlier version read the partial sums, summed them on the host and uploaded the result again, and `float(yc @ yc)` was a hidden blocking read); `_gpu_route_bases_batched` launches every candidate basis and reads all |corr| vectors once. Blocking calls of the 100000 x 100 fit 12029 -> 10817; `abs_corr_tiled` (264 calls, 1.5 s) and the routing reads (256 calls, 1.2 s) fell to 32 + 32 calls. The plain bench wall is unchanged inside the noise (36.4 / 36.9 s against 36.5 / 36.6 s): the blocked time of these sites was about 2.7 thread-seconds of the 31, and the stage that holds them is not on the critical path alone. The selection differs in one column by an algebraically equal form (`add(x2,(g__add__x4))` against `sub(.., add(neg(x2),neg((g__add__x4))))`, the near-tie of the |corr| of two equal expressions); 80 tests of the kernel and the routing parity pass.
Finding: the call count can be cut by large factors while the wall hardly moves; the remaining wall is the serial chain of the stages (14 s on the main thread plus the two concurrent groups), so the next measurement for each step is the critical-path length of the stage, not the number of reads.

## Progress 2026-11-30 (evening), blocking calls of the 100000 x 100 fit (asnumpy plus its Stream.synchronize, callers attributed): 14857 -> 9786; blocked thread-seconds 38.4 -> 28.0
Done, each with equality of the values (1e-9 or better) and of the selected features: external-validation batch by VRAM (2729 -> 100 analytic-gate dispatches), binned-aggregate grouped CMI (364 -> 91), basis routing |corr| on the device with one read (264 + 256 -> 32 + 32), cell validity / dedupe bounds / KSG redo flags one read each, grouped-agg relevance filter marginal MI batched (128 -> 2), grouped-quantile added information multi-source (129 -> 1), ALS singular-solve fallback as d x d pseudo-inverse.
Largest remaining sites (calls): _plugin_mi_classif_batch_cuda_resident 523 (callers: cheap_row_argmax_scan per triple 80 single-column MI, bootstrap MI replicates 60 x 4 columns, orth auto scorer 20 + 20, integer lattice 20 + 10, best_existing_op_mi_resident 80 and its _many 51 and gate_grid 52 (those are 25000-column calls: their time is kernel time, not read latency), cross-basis _resident_mi 59, routing_scores_on_device 52), joint_entropy_gpu 357 (182 from the grouped CMI: batched_cmi_gpu syncs five times a call for the cardinalities of z, y|z and yz; precomp_yz would skip them), batched_cmi_gpu 224, als_sweep_fused 155 (one per pair), leg_code_matrices 135 (one per column), gpu_discretize_codes_host 108, rank-bin MI block 99.
Observation: a cross-thread coalescer cannot merge these: the stage threads issue about ten such calls a second each, so two arrive within a few milliseconds of each other in about one case of ten; the reductions must come from batching inside one thread (what the steps above did).

## Per-stage census 2026-11-30 (night): where the blocking reads of a 100000 x 100 fit come from, by the innermost timed FE stage
The reads are spread over about thirty stages, none above 8 percent: binned_numeric_agg 371 (all of it the per-group CMI that is now one multi-group call), materialise_and_finalise_fe_candidates 312, check_prospective_fe_pairs 331 (the whole pair scoring: 22 reads per scored pair on average, median 5, max 105, so pair acceptance moved to the device would touch about 1100 of 9300), conditional basis routing 169, row_argmax 162, mid_a cascade body 155, retain_usable_raw_columns 124, conditional gate 107, orth auto scorer 105, batched perm null admissions 104, conditional quantile rank 90.
Done in this step: `batched_cmi_groups_gpu` (new module `_fe_batched_cmi_groups`): the CMI of every (group, aggregate) pair of the binned-aggregate gate with the entropies and cell counts of z and (y, z) kept on the device, two reads for all pairs (371 -> about 4); values equal the per-candidate ones to 2e-15; blocking calls 9271 -> 8557, blocked thread-seconds 25.7 -> 23.5.
Consequence for the plan: the remaining reduction is thirty stage-sized changes of this kind (each takes the per-item loop of a stage and moves its decision arithmetic to the device), not one change; the largest next are materialise_and_finalise_fe_candidates (312), the conditional basis routing (169) and row_argmax (162).
