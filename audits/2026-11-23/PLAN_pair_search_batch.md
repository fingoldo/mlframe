# Pair search that scores all operators of all pairs in one batch (owner request 2026-12-01)

Owner: "перебор пар, который оценивает все операторы всех пар одним батчем".

## Where the pair search stands (measured 2026-12-01, default configuration, GTX 1050 Ti)

| frame | `check_prospective_pairs` | `score_one_pair` | `pair_family_gate` | share of the fit |
|---|---|---|---|---|
| 10000 x 5 binary | 3.98 s (1 call) | 43 calls, 72 ms each, 3.09 s | 17 calls, 32 ms, 0.54 s | 4.0 of 11.1 s |
| 100000 x 100 binary | 10.15 s (2 calls) | 24 calls, 364 ms each, 8.73 s | 12 calls, 112 ms, 1.34 s | 8.7 of 42.9 s |
| 100000 x 100 continuous | about 20 s | 19-34 s family wall | | 20 of 120 s |

The search runs on the shared 30000-row FE subsample, so the cost per pair grows with the candidate count and not with n.

py-spy (thread time, 100000 x 100 binary, inside `_score_fe_pair_batch`, 17.6 s): candidate production and the analytic MI gate 7.2 s (41 percent: `_dispatch_batch_mi_with_noise_gate` 4.1, `resident_analytic_gate` 3.8, of that the fused MI kernel wait 3.5), emission with the external validation 5.6 s (32 percent: `_emit_pair_features_step2_read_here_once` 4.3), the per-pair family gate 3.5 s (20 percent), the operand-column resolve 3.3 s, the interaction acceptance (`pair_regression_stats`) about 0.7 s a fit at 10000 rows.

## Today's flow, per pair, in pair order

1. `_score_one_pair_part2/7`: take the pair's chunk of candidates (all unary x unary x binary forms, `_fe_chunks`, materialised on the device by `_extval`-style kernels), discretise, one batched MI with the noise gate (`batch_mi_with_noise_gate`, analytic gate on the device).
2. `_score_one_pair_part4`: per-bin-function times, prevalence / prewarp / marginal-uplift / usability acceptance (`_pair_interaction_accept`), noise-wrap veto.
3. `apply_pair_family_gate_from_state`: the family-wise maxT test over the pair's own configurations (family = one pair, K = its configurations, 9999 permutations of the labels).
4. `_emit_pair_features`: leaders, multi-emit, external validation on extra rows (consumes `_rng_extval` in pair order), survivor materialisation.

Cross-pair state that fixes the order: `_rng_extval` (consumed only in step 4), the first-pairing-wins prewarp / gate-med specs per variable (`st._prewarp_specs`), the shared candidate buffer `final_transformed_vals_shared` and `chunk_state` (lazy chunk load / reset), `times_spent`, the rejection ledger. With worker threads (`score_pairs_concurrently`, n >= 50000) the results are already folded in pair order, so the order is the contract.

## Target: phases over a group of pairs

A. gather: for a group of G pairs, steps 1-2 up to the `_any_accept` verdict, keeping each pair's state (`st`), candidate codes and MI vectors; the production of the candidate blocks of the whole group goes through one device chunk (`_device_extval_chunk` sizes it from the free VRAM).
B. one multi-family gate: `family_pass_families(families, y, alpha, n_perm, decide)`: every family keeps its own K and its own null maximum, but the label permutations are drawn once and the columns of all families are scored in the same kernel launches (today: one launch series and one label shuffle per pair).
C. finish in pair order: apply each pair's gate verdict, then the acceptance flags that depend on it, then step 4 (emission, `_rng_extval`) exactly as now.
G is bounded by the free VRAM (a group's candidate codes stay resident until phase C): 24 pairs of about 1000 candidates at 30000 rows is 3 GB of int8 codes, so G is a handful at the current card and the whole set on a larger one.

## Invariants (a change that breaks one is not done)

- the selection is the same on the contract suites (create-keep-drop F-series, F2 grid, biz_value pair tests) and the per-pair verdicts, MI values and emitted columns are equal (floats to 1e-9);
- `_rng_extval` and the prewarp specs are consumed in the same order as the serial loop;
- the family of the maxT test stays one pair (a pooled family over pairs would change the statistics; not done);
- a failure of the batched path falls back to the per-pair path of today, logged at WARNING;
- every increment ships with a test that fails on the parent, an equality test against the serial path, and a profile row.

## Increments, in order of risk

1. `family_pass_families` (phase B) with the equality test against calling `family_pass_batches` per pair (same seed, same permutations); wire it into the grouped driver behind `MLFRAME_PAIR_GROUP=1`. Expected: `pair_family_gate` 1.34 s -> 0.3 s at 100000 x 100, 0.54 -> 0.15 s at 10000 x 5.
2. Split `_score_one_pair` into gather and finish halves (no behaviour change), driver loops G pairs gather -> gate -> finish. Expected: none by itself; it is the seam.
3. Phase A: one production + MI dispatch for the group (the largest share, 41 percent): the chunk producer already materialises a chunk of pairs, the MI dispatch is per pair; one `batch_mi_with_noise_gate` call over the group's stacked codes with per-pair segment offsets. Expected: the analytic-gate wait 3.8 s -> about 1.5 s.
4. Interaction acceptance (`pair_regression_stats`) for the group on the host while the device runs phase A/B (overlap).
5. Emission: the external validation of the group's admitted pairs in one device chunk (4.3 s of thread time at 100000 x 100 is read-once chunks; one chunk for several pairs).

## Honest expectation

At 100000 x 100 the pair search is 8.7 of 43 s: all five increments together can take 4-5 s of it, which is the largest single move left toward 30 s but not enough alone (the other candidates: the hybrid variants 34 s -> already lowered, the cascades 14 s, the screen 23 s on the continuous target). At 10000 x 5 the pair search is 4.0 of 11 s: batching takes about 2 s of it; 1 s for the whole fit needs fewer stages as well (see PLAN_device_sync_reduction.md, "10000 x 5").

## Done 2026-12-01: the host recompute of the pair candidates moved to the device (first step of the pair-search work)
Reading of the sync census (`sync_pair.py`, 100000 x 100 binary, only the pair-search stages): 384 device reads in the whole pair search, 1.17 s of wall inside them (the largest: `_bin_held_block` 0.9 s); the synchronisations are NOT where the pair stage's time goes. A main-thread py-spy of the pair search (11.3 s) put the time in `_score_recompute_blocked` (4.4 s: one numpy operator call per candidate on the host), `_emit_pair_features` 2.2 s, the per-pair family gate 1.95 s.
Cause of the host recompute: `_can_hoist_shared_buffer` refused the 577 MB host candidate buffer against a budget of 47 MB (3.7 GB free: raw 0.4 x available divided by the peak-overhead factor and the worker count), and without the buffer the fused device kernel of the buffered path was not reachable, so half of the pairs (12 of 24 calls) fell to the host recompute. Fix: the blocks of the recompute path are materialised and binned by the same fused kernel (`gpu_materialise_discretize_codes_host`, no host float matrix), the host redo is the fallback of a failed block. Result: `_score_recompute_blocked` 12 calls 4.46 s -> 0.75 s; the 100000 x 100 binary fit 48-51 s -> 41 s. Test: `test_pair_recompute_blocks_on_device.py` (same selection with device and host blocks at 40000 rows; the device run used device blocks, the host run none).
Left of the plan: increments 1-5 above (the multi-family gate for the 1.95 s, the group driver, the group MI dispatch, the emission chunk); the `test_fe_extval_chunked_batch.py` red is a free-RAM dependent failure (it fails with the device materialise off as well: the buffered and the recompute runs number the configurations differently, 7680 against 1740) and predates this change.

CORRECTION 2026-12-01: the first version of the device blocks read the host code buffer UNFILLED (the resident-codes handoff defers the host copy by default; the call returns zeros until `ensure_host_codes_filled`), so the 0.75 s / 41 s figures above were measured on all-zero codes and the equality test passed because the other pairs carried the selection. Fixed (the fill is called after the fused call) and a test compares the codes of a device block with those of a host block element by element (it fails without the fill: 27002 of 30000 rows differ). Honest figures: `_score_recompute_blocked` 12 calls 4.46 s -> 1.27 s; the 100000 x 100 binary fit 48-51 s -> 43-46 s.

## Audit of the places that take a host path where a device path exists (owner: "найти и исправить ВСЕ подобные места", 2026-12-01)
Tool: `python -m mlframe.feature_selection._benchmarks.profiling.host_path_census --n 100000 --p 100` (new, in the repository): one fit after a warm-up, three counts: (1) every `ktc_device_chooser` decision by kernel (host / device calls and work), (2) every log record that names a decline, fallback or failure, (3) every host copy of resident pair-search codes with its caller.
Result on the binary 100000 x 100 fit after today's changes: (3) none (the MI gate and the family gate of the recompute blocks now read the resident codes; before, the blocks queued host arrays and the family gate stacked, deduplicated and scored them on the host: `apply_pair_family_gate_from_state` 2.6 s of the 5.7 s main-thread pair search); (2) only "per-stratum null CMI declined (needs codes <= 255, strata >= 256)", twice; the hoist-budget declines of the pair buffer are still logged but no longer cost a host recompute; (1) two host choices at real size, both measured by the tuning cache: `occupied_joint_k_backend` (one call, work 5.8e8) and `column_scan_backend` (4 calls, 2e7), and `fe_copula_columns_device` (24 small calls). The host leaves of the main thread (numpy / scipy under an mlframe frame, 11 s of 48): `_materialise_one_unary` 1.0 s (pair-setup unary operands on the host), `_masked_rho` of the engineered dedup scan 1.4 s (the device twin is tried first), `_content_probe` 0.25 s, the rest below 0.2 s each.
Fixed today (the class "a device block is consumed through a host copy"): the pair recompute blocks (materialise + bin on the device, resident codes to both gates, host fill only for a host reader; element-wise equality tests). Next candidates by size: the pair family gate's host remainder for hoisted chunks, `_materialise_one_unary`, the masked Spearman of the engineered dedup scan.

## Class-tiled family null kernel (v4), 2026-12-01
The device family gate never applied to a continuous target: the shared-memory kernel (v2) holds the `n_y - 1` class bit sets of a permutation in the 48 KiB of a block (at most 12 classes at 30000 rows) and a continuous target has 20 label classes, so `_FamilyOnDevice` raised "shape outside the bit-set kernels" and the host gate ran (stack, deduplicate and score on the host; 43 calls, 2.5 GB copied back over a fit, `stage:pair_family_gate` 9-12 s of a 21-26 s pair search at 100000 x 100). v4 tiles the classes through shared memory (as many as fit, at most 24; the last class is counted too, its joint count with a bin is the remainder), re-reads a column's bin words once per tile (twice for 20 classes at 30000 rows) and sums `table[count]` in double: the same terms as v2, added tile by tile, so equal to v2 to the rounding of a double sum (test to 1e-12), and the device gate decides like the host gate for 20 classes (test with the lazy resident columns of one chunk). `MLFRAME_FAMILY_BITS_V4=0` turns it off.
A/B on the continuous 100000 x 100 fit (interleaved, v4 off / on): `check_prospective_pairs` 25.1 / 14.0 s and 26.1 / 17.4 s, `pair_family_gate` 11.2 / 0 s and 12.0 / 0 s, host copies of resident codes 2.5 GB / 0; the whole fit 133.1 / 133.6 s and 150.6 / 145.4 s: the pair search is 8-11 s shorter, the wall of the whole fit moves inside the run-to-run spread of this card (+-10 percent, 76-79 C at idle), so the pair search is not alone on the critical path of this fit.

## Continuous 100000 x 100 after the sync and class-count fixes (2026-12-01, one clean run, nothing else on the machine)
A first timing of this change ran beside a second copy of the same script (a background start I took for dead went on running; both fits shared the card and wrote the same log): its figures (fit about 177 s, `fe_step` 75.8 s) are discarded. Clean run: the whole fit 102.5 s (119.6-143 s in the earlier runs of the day); `pair_gates_batch` 10.2 -> 1.1 s (the device conditional max-T takes up to 32 label classes: a continuous target has 20, the old cap was 16, so the 25-permutation null was counted on the host); `fe_step` 46.9 -> 34.1 s. The permutation null of the CMI redundancy gate reads its level counts once on the host and no longer runs the device range guard for the pipeline's own codes (guard calls of the null 462 -> 0, guard wall 1.15 -> 0.64 s).
What is left on the main thread of the continuous fit: `early_a_part1` 13.8 s, `materialise_and_finalise` 16.1 s (of it about 7.7 s is the wait for the device nulls of `apply_cmi_redundancy_gate`: 462 nulls of about 16 ms; the sort of 25 values only shows the wait), `screen_predictors` 6.0 + 8.7 s, `assign_support_tail` 14.7 s (`residual_rescue` 7.6 s: the leave-one-out `_unsupported_columns` on the host, 6.6 s; `unary_credit` 2.9 s).

## Continuous 100000 x 100 after the batched leave-one-out prune (2026-12-01, one clean run, single process)
Wall 104.8 s (the previous clean run 102.5 s: within the run-to-run noise). Main-thread stages: `screen_predictors` 6.1 s and 8.9 s (second pass), `fe_step` 34.5 s of which `materialise_and_finalise` 16.2 s, `assign_support_tail` 13.5 s: `unary_credit` 3.0 s, `residual_rescue` 6.2 s (earlier 6.7-7.6 s) with `rescue_prune_unsupported` 3.0 s. The prune ordering shrank; the wall did not move because the critical path is elsewhere (cascades, the wait for the device nulls in `materialise_and_finalise`). Next candidates by measured thread time: zero-yield cascade families (`modular` 2.5 s, `oof_warp` 2.5 s, `grouped_quantile` 2.3 s, `pairwise_modular` 0.9 s) and `honest_host_prep` 2.0 s.

## Rejected 2026-12-01: skipping the permutation null of a candidate that cannot win the greedy round of the CMI-redundancy gate
Idea: a round's winner has the largest excess (CMI minus null mean), excess <= CMI, so a candidate whose CMI is below the best excess found so far could skip its null (462 nulls of ~16 ms in `materialise_and_finalise`). Built it (scoring order: analytic-floor candidates first, the rest by decreasing CMI; equality of admitted set and diagnostics held) and measured: NO null was skipped. In the nulls' regime (cells too sparse for the analytic floor) the plug-in CMI is dominated by the finite-sample bias: a noise candidate has CMI 0.77 and null mean 0.76 (excess 0.006), so CMI is no bound for the excess and the best excess is far below every candidate's CMI. A rigorous lower bound of the null mean does not exist short of drawing it (the analytic df / 2N is exactly what is not valid there). Reverted. What remains for these nulls is making each one cheaper (one batched launch over the candidates of a round sharing y and z) rather than fewer.
