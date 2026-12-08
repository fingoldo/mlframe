# _heldout_gate_gpu (2026-12-08, GTX 1050 Ti)

Device scoring of the held-out cubic gate (`_heldout_smooth_r2_fast`, 500 calls, 3.3 s thread time at 100000 x 500). Per column: sort of packed (monotone float32 bits << 32 | row) keys, then the fused kernel
`heldout_sums` (grid 8 blocks x column, 128 threads) reads the sorted keys once, takes the tie-run average rank (walk capped at 64: a longer run goes to the host), and accumulates the train / validation
power sums and y-moments in float64 with warp-shuffle reduction; the 4 x 4 solve and the squared error (`sse = sum y^2 - 2 c.W + c.V.c`) follow in cupy. float32 columns only (the keys are float32 bits).

nvprof, 64 columns x 100000 rows, kernel `heldout_sums`:
- first version (cupy elementwise ranks + sums): 0.091 s block; cupy sort + searchsorted ranks were 64 % of it
- fused, local-memory accumulators (index by train/val flag): 12.3 ms, occupancy 0.24, gld_efficiency 27.8 %
- accumulators in registers (branch on the flag): 5.17 ms
- warp-shuffle reduction (shared 22.5 KB -> 1.4 KB per block): 5.16 ms, achieved_occupancy 0.43, sm_efficiency 94.5 %, gld_efficiency 27.8 % (the row gathers `is_val[row]`, `y[row]` follow the sorted order)
Block total 0.073 s against 0.47 s serial host (the 512 sort launches and the key packing are the rest, 29 ms of GPU time).
In the fit (100000 x 500, interleaved): scan prefetch 0.95 / 0.97 s device against 0.81 / 0.78 s pooled host, relevance ranking 1.18 / 1.19 s against 1.74 / 1.58 s; wall 127.4 / 126.7 against 124.0 / 126.6 s, GPU_UTIL 42.2 / 42.0 against 41.0 / 42.6 %.
Equivalence: tests/feature_selection/gpu/test_heldout_gate_gpu.py. Entry `heldout_gate_backend` (device against the pooled host).

## cProfile, launches, utilization
cProfile of the extra-basis scan at 100000 x 500 (host path): `_adaptive_fe_ok_for_col` 500 calls, 3.32 s thread time (`_heldout_smooth_r2_fast` rank + cubic solve); with the device gate the 500 calls cost 0.001 s and the scan prefetch 0.95 s.
Kernel launches per call: one `heldout_sums` launch per 64-column block, plus 8 sort launches per column (radix sort histogram / one-sweep passes: 512 per block of 64 columns) and 12 elementwise key-packing launches per block; the sort is the unfused remainder.
Whole-GPU figures (nvprof, 64 columns x 100000 rows): block GPU time 29 ms of 73 ms wall (the rest is launch gaps), `heldout_sums` 5.16 ms = 18 % of the GPU time, sm_efficiency 94.5 %, achieved occupancy 0.43, dram read throughput 16.6 GB/s of 112 GB/s,
fit-level GPU utilization 42.2 % device against 41.0 / 42.6 % host. Host twin `heldout_moments_njit` (22 moments of one column) pins the kernel in tests.

## Single block sort (2026-12-08)
The 512 per-column sort launches per 64-column block became one radix sort of the flattened keys (`column << (32 + rb) | value << rb | row`): block wall 73 -> 37 ms, launches per block from about 520 to about 25.
In the fit the scan prefetch is 0.70 / 0.72 / 0.79 s on the device against 0.76 - 0.81 s on the pooled host (it was 0.95 - 0.97 s with per-column sorts). Device is the swept default again (`heldout_gate_backend`).
