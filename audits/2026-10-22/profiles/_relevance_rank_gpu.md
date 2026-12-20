# _relevance_rank_gpu (2026-12-08, GTX 1050 Ti)

Device form of `_relevance_score` (between-bin variance of y over 64 quantile bins, 50000 rows, every scanned column): packed (value bits << 32 | row) keys sorted per column, then the fused kernel `bin_moments`
(one block per column, a thread takes a contiguous chunk of sorted positions so it sums in registers and adds to the shared 64-bin table once per bin). Host twin `relevance_score_njit`; float32 columns; entry
`relevance_rank_backend` in the module.

cProfile of the fit at 100000 x 500: `_adaptive_cols_by_relevance` 2 calls, 1.2-1.7 s on the edge pool (a stable sort of 50000 rows per column).
nvprof, 64 columns x 50000 rows, kernel `bin_moments`:
- one thread per position (stride loop, shared double atomics, all threads of a warp in one bin): 15.2 ms, achieved_occupancy 0.84, gld_efficiency 30 %
- chunked per thread, register sums: 4.27 ms, achieved_occupancy 0.72, gld_efficiency 18.8 % (the chunk reads are strided; the y gather follows the sort order), dram_read_throughput 35.8 GB/s, sm_efficiency 86.9 %
Kernel launches per call: 1 `bin_moments` per block plus the per-column sort (about 8 launches per column) and 12 key-packing launches; the sort is 77 % of the GPU time (5.7 ms of 24 ms for 64 columns).
Block wall 54 ms for 64 columns (the host serial njit twin takes about 3.4 s on the same block, compile included).
Fit-level utilization and wall, 100000 x 500, interleaved device / host: ranking calls 0.65 + 1.39 s / 0.55 + 0.73 s; TOTAL_WALL 126.6 / 129.9 s against 126.7 / 124.6 s; GPU_UTIL 41.7 / 41.5 % against 40.9 / 41.4 %.
The per-column sort launches queued behind the other stages in a fit (first version: ranking 0.65 + 1.39 s against 0.55 + 0.73 s on the host), so the block sort became ONE radix sort of the flattened keys
`column << (32 + rb) | value << rb | row` (shared with `_heldout_gate_gpu._sorted_keys`): launches per block fell from about 520 to about 25, block wall 54 -> 27 ms for 64 columns x 50000 rows
(sort 4.9 ms over 8 launches, `bin_moments` 3.96 ms, key packing 4.5 ms, upload 2.2 ms). Fit, interleaved: ranking calls 0.42 + 0.37 / 0.38 + 0.68 / 0.39 + 0.40 / 0.38 + 0.54 s on the device against 0.54 + 1.05 / 0.54 + 0.70 s on the host;
TOTAL_WALL 125.3 / 122.2 s, GPU_UTIL 41.4 / 41.1 % (host 124.1 - 128.6 s, 40.4 - 42.3 %). Device is the swept default (`relevance_rank_backend`), the force flag is MLFRAME_RELEVANCE_RANK_DEVICE=0|1.
Equivalence: tests/feature_selection/gpu/test_relevance_rank_gpu.py (continuous, tied, constant and negative-zero columns, device and njit twin equal to the host score).
