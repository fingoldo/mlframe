# _relevance_rank_gpu (2026-12-08, GTX 1050 Ti) - opt-in (MLFRAME_RELEVANCE_RANK_DEVICE=1)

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
Inside a fit the per-column sort launches queue behind the other stages, so the device is slower than the pooled host: opt-in only. Next lever: one batched device sort of the whole block (no per-column launches).
Equivalence: tests/feature_selection/gpu/test_relevance_rank_gpu.py (continuous, tied, constant and negative-zero columns, device and njit twin equal to the host score).
