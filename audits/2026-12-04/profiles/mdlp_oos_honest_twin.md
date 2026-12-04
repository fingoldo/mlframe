Written for: the maintainers reviewing the 24-hour CUDA kernel profiling task.

# _mdlp_oos_honest_twin_gpu, production reachability 2026-12-04

Kernels: holdout_keys, lower_rank, pair_keys, mark_hold, hold_gather, decode_keys, unique_flags, oos_cuts_split_par.

Production callers: none. The production path uses the CPU module _mdlp_oos_honest_njit (imported by _honest_mdlp_null.py).
oos_mdlp_cuts_dev and oos_dedupe_dev are used only by tests/feature_selection/gpu/test__mdlp_oos_honest_twin.py.
oos_mdlp_cuts_hashed_ref is imported only by _mdlp_oos_honest_null_twin_gpu.py, which has no importers.

No wall or nvprof measurement is taken: profiling an unreachable path would not inform any KTC decision.
Decision for the user: keep as a tested reference (no KTC entry), or delete with its test (not done here).
