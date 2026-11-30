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
