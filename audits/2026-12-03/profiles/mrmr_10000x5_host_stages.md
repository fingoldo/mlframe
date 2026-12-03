# 10000 x 5 MRMR fit: host stages (2026-12-03, HEAD cb93ab26a)

Fit wall, three seeds after warm-up: 4.24, 4.15, 4.14 s (median 4.15 s); target 1 s.

yappi (wall clock, all threads) on the same fit, total ttot in seconds (nested calls overlap, so the rows are not additive):
- `fe_decide_on_subsample` 6.01 (42 calls)
- `MRMR._run_fe_stage_cascades` 4.01; `_fe_stage_cascade_early_a` 2.30; `_stage_mid_b` 1.64; `_run_later_cascades` 1.69
- `_hybrid_orth_family_variants` 1.56 (`_group1` 1.29)
- `_run_fe_step` 1.33
- `_stage_early_b` 1.06 (`binned_numeric_agg_with_recipes`)
- `_cold_check` (KTC cold-cache check, background thread) 1.67

The cold-cache check looks large in yappi but is not on the critical path: an A/B on the fit (check patched out) gives 4.15 s median
without it against 4.13 s with it. It runs on a daemon thread and only its CPU share shows up in the wall profile. Not optimized.

Reading: the cascades already run on a thread pool (`run_stages_concurrently`, `run_planned_lanes`), so the fit wall is set by how the
lanes overlap, not by the sum of the rows above. Reducing the wall to 1 s needs the cascades' own work reduced or moved to the device,
without removing a family from the selection (the user's constraint).

## Main-thread own time (cProfile, sorted by tottime)

The top own-time entries of the main thread are all below 0.1 s: `warm_start_als_seed` 0.097 s (37 calls), `_als_solve` 0.097 s (259),
`_power_centered_batch_njit` 0.066 s, `_newton_kernel` 0.059 s, `lstsq` 0.055 s (104), `_var` 0.055 s (1065 calls), and a long tail of
small kernels. The 4.1 s fit is spread over hundreds of small costs with no single hotspot; a local optimization of one function cannot
reach 1 s. Reaching the target needs a structural change in how the stages are scheduled or how many FE candidates they evaluate, and
removing a family is ruled out by the selection constraint.
