# _parity_prep_gpu (2026-12-08, GTX 1050 Ti)

Device preparation of the parity scan for a block of float32 columns: the 1 % / 99 % quantiles (period grid), the finiteness flag and the raw-column MI (`_raw_mi`). One radix sort of the block's packed
(value, row, class) keys (`_heldout_gate_gpu._sorted_keys`, class label in the low 3 bits), then three fused kernels over 8 blocks per column: `parity_levels` (tile scan with warp shuffles, distinct count, quantile picks),
`parity_codes` (level codes or the codes of the unique quantile edges by integer comparison of monotone keys, (code, class) table with shared-memory atomics), `parity_mi` (plug-in MI with the host's term order).
At most 8 classes and float32 columns; others take the host path. Host twin `parity_prep_njit`; entry `parity_prep_backend` in the module (device against the pooled host preparation).

cProfile of the fit (100000 x 500): `hybrid_parity_fe_with_recipes` 2 calls, 2.84 / 3.18 s of wall each on the host: `_raw_mi` 500 calls, 5.1 s thread time (10 ms each: np.unique, 11 quantile edges, searchsorted, contingency),
`_parity_grid` 500 calls 0.99 s (serial, main thread), `_dense_codes` 501 calls 1.0 s (the same y every call), plus the finite test and two copies per column down the strided column.
nvprof, 64 columns x 100000 rows (3 blocks of 24): block wall 0.048 s against 0.62 s serial host. First single-kernel version: 2.47 ms per launch, achieved_occupancy 0.44, gld_efficiency 10.6 %, dram 22 GB/s, sm_efficiency 85 %.
Three-kernel version: `parity_codes` 367 us per launch (251 - 426), achieved_occupancy 0.87 - 0.95 (0.92), gld_efficiency 49.8 % (a 64-bit key is read per 128-bit sector pair, the rest is the key width), dram_read_throughput 44.7 GB/s,
sm_efficiency 94.7 %; `parity_levels` 186 us, `parity_mi` 37 us. The kernels are 3.2 + 1.6 + 0.3 % of the GPU time of the block, the radix sort is the rest.
Launches per call (one column block): the radix sort of the packed keys (cupy's, its internal passes), seven zero-fills of the outputs and the three fused kernels `parity_levels`, `parity_codes`, `parity_mi`; five reads back.
In the fit: stage wall 2.84 / 3.18 s (host) -> 0.66 s (device, both calls 1.32 s together against 5.69 / 6.35 s). TOTAL_WALL 128.8 / 156.9 s host and 134.8 s device in this series (GPU at 72 - 78 C, throttle reasons 0x24:
the wall of the whole fit is not separable from the thermal noise here); GPU_UTIL 40.8 / 57.7 % host, 40.6 % device.
Equivalence: tests/feature_selection/gpu/test_parity_prep_gpu.py (continuous, few-level, two-valued, tied and non-finite columns: quantiles, raw MI, finiteness flag, njit twin), tests/feature_selection/fe/test_parity_fe.py with the device forced.
Kernel launches per call: one radix sort and three fused kernels (`parity_levels`, `parity_codes`, `parity_mi`) per block of columns, so a 64-column call of 3 blocks issues 3 sorts and 9 kernel launches (the earlier single-kernel version issued one launch per block).
