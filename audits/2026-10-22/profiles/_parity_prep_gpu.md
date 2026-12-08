# _parity_prep_gpu (2026-12-08, GTX 1050 Ti)

Device preparation of the parity scan for a block of float32 columns: the 1 % / 99 % quantiles (period grid), the finiteness flag and the raw-column MI (`_raw_mi`). One radix sort of the block's packed (value, row)
keys (`_heldout_gate_gpu._sorted_keys`), then the fused kernel `parity_prep` (one block per column, 256 threads, chunked reads of the sorted keys): numpy-linear quantiles in double, distinct-value count with a block scan, the
level codes (at most 10 levels) or the codes of the unique quantile edges, the (code, class) table in shared memory, the plug-in MI with the host's term order. At most 8 classes and float32 columns; others take the host path.
Host twin `parity_prep_njit`; entry `parity_prep_backend` in the module (device against the pooled host preparation).

cProfile of the fit (100000 x 500): `hybrid_parity_fe_with_recipes` 2 calls, 2.84 / 3.18 s of wall each on the host: `_raw_mi` 500 calls, 5.1 s thread time (10 ms each: np.unique, 11 quantile edges, searchsorted, contingency),
`_parity_grid` 500 calls 0.99 s (serial, main thread), `_dense_codes` 501 calls 1.0 s (the same y every call), plus the finite test and two copies per column down the strided column.
nvprof, 64 columns x 100000 rows (3 blocks of 24): block wall 0.076 s against 0.80 s serial host. Kernel launches per call: 3 `parity_prep` (one per block) plus 8 sort launches per block (one flat radix sort), 12 key-packing launches.
`parity_prep`: 2.47 ms per launch, 25 % of the GPU time (7.4 ms of 29 ms; the sort is 9.8 ms), achieved_occupancy 0.44 (0.29 - 0.52), gld_efficiency 10.6 % (a thread reads its own contiguous chunk of keys), dram_read_throughput 22 GB/s of 112,
sm_efficiency 85 %. The chunked read is the next lever (a coalesced read needs a warp-level run scan).
In the fit: stage wall 2.84 / 3.18 s (host) -> 0.66 s (device, both calls 1.32 s together against 5.69 / 6.35 s). TOTAL_WALL 128.8 / 156.9 s host and 134.8 s device in this series (GPU at 72 - 78 C, throttle reasons 0x24:
the wall of the whole fit is not separable from the thermal noise here); GPU_UTIL 40.8 / 57.7 % host, 40.6 % device.
Equivalence: tests/feature_selection/gpu/test_parity_prep_gpu.py (continuous, few-level, two-valued, tied and non-finite columns: quantiles, raw MI, finiteness flag, njit twin), tests/feature_selection/fe/test_parity_fe.py with the device forced.
