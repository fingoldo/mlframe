Written for: the maintainers reviewing the 24-hour CUDA kernel profiling task.

# root_decision_packed (_numba_utils_root_decision_twin_gpu), wall 2026-12-04

Caller: _mdlp_honest_bycol_hashed_pipeline (root precheck over permutations, one batch of columns per call).
Batch: 256 columns, W=47 words per column, seed 0 (same construction as the twin test).

Median wall per call, 5 repeats (device includes host-to-device of the bit matrix and device-to-host of the verdicts):
- device batch: 4.59 ms
- host loop of root_decision_packed: 3.12 ms (3 repeats)
- verdict mismatches: 0 (exact int match)

Conclusion so far: the device is slower on the total wall at this size. Next step: kernel-only time and the launch
counters (nvprof, occupancy, SM efficiency) to see whether the one-block-per-column launch is the limit or the transfers are.

## Kernel-only time and counters (nvprof, 20 calls, 256 columns, W=47)
- static kernel root_decision_packed: avg 4.08 ms per call (99% of GPU time); achieved occupancy 0.091; SM efficiency 95.8%; gld efficiency 76.1%; 64 registers; 24.5 KB static shared memory per block.
- Cause: the three per-thread arrays were sized for _MAX_THREADS=1024 (24 KB) while the launch uses 64 threads; at 96 KB shared per SM only 3 blocks fit, which is 9% occupancy.

## Change
Dynamic shared memory of 24 bytes per launched thread (root_decision_packed_dyn). Same algorithm; the static kernel is kept for comparison (variant="static").

Result: achieved occupancy 0.382 (SM efficiency 91.4%, gld 76.1%). Wall per call 4.7 ms (static) -> 3.74 ms (dyn), host loop 3.12 ms.
Verdicts: 0 mismatches against the host for both variants (seeds 0 and 1, 256 columns).
Default is now variant="dyn". Test: tests/feature_selection/gpu/test__numba_utils_root_decision_dyn_shared.py (7 passed with the twin test).
Remaining gap: the device is still slower than the host at this batch size; the next step is the global load efficiency (76%) and the per-column launch.
