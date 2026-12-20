# _fourier_axis_fit_gpu (2026-12-08, GTX 1050 Ti)

`(lo, span)` of the Fourier axis of every scanned column and power in one device pass, as `_fit_fourier_for_col` / `_detect_heavy_tail_numpy` / `_robust_lo_hi` of `hermite_fe/_hermite_robust`. The two medians
(of the column and of its absolute deviation) run in the fused kernel `median_pair`: one block per column, a 4-pass radix select on the order-preserving bits returns the two middle values; the rest is cupy
reductions (min / max, masked extremes, the 10x outer band and gap test). A collapsed-MAD column is fitted by the host function. float32 blocks only (other dtypes use `cupy.median`). Host twin `median_pair_njit`;
entry `fourier_axis_fit_backend` (device against the per-column host fit, in the module).

Host cost: 1100 `_fit_fourier_for_col` calls, 6.33 s of thread time inside the 3.11 s wall of generate_extra_basis_features (100000 x 500, instrumented cProfile run).
nvprof, 64 columns x 100000 rows, one block fit:
- cupy median (merge sort of the 2-D block, twice): 103 ms wall, 90 % of the GPU time in `DeviceMergeSortMergeKernel` / `DeviceMergeSortBlockSort`
- radix-select kernel: 12 ms wall, `median_pair` 3.36 ms per launch (2 launches, 55 % of the GPU time), achieved_occupancy 0.80, gld_efficiency 100 %, dram_read_throughput 62 GB/s of 112 GB/s, sm_efficiency 86 %
Kernel launches per call: 2 `median_pair` + about 25 elementwise / reduction launches per power and block.
Whole-GPU utilization at the fit level, 100000 x 500: 37.8 / 38.0 % with the cupy-median version (TOTAL_WALL 124.0 / 125.6 s against about 128-130 s before).
Equivalence: tests/feature_selection/gpu/test_fourier_axis_fit_gpu.py (clean, spiked, lognormal, uniform, tied, collapsed-MAD columns; medians exactly equal to `cupy.median`).

## Finite / spread tests from the device (2026-12-08)
The scan tested every column on the host: `np.isfinite(x).all()` and `_std_vs` (a max / min pass) down the STRIDED host column (a column of a row-major frame block is 2000 B apart row to row: about 1 ms per pass at 100000 rows,
1300 `_std_vs` calls = 1.45 s of thread time), and built `z = (x**p - lo) / span` for every column and power although the sink path only reads it where a detector runs. `fit_axes_block` already reduces min / max / finiteness of the
whole block on the device, so `prefetch_axis_fits(..., ranges)` returns `max - min` per (column, power) and the scan takes finiteness and the spread test from it (`_spread_ok`: range / sqrt(2 n) > 2e-12 settles it, else the host test),
builds the powered column and `z` only where read (`_xp`, `_z` lazily). `_fourier_extra_basis`: 1000 calls 6.9 s -> 2.1 s thread time (5.9 -> 2.1 in the previous pair), `_std_vs` calls 1300 -> 400. Wall at 100000 x 500 was not separable from
box noise in this pair (GPU at 78 C, SM clock 1721 MHz, throttle reasons 0x24 = software thermal + power cap: 137 / 140 / 145 s for the same code state that gave 116 - 125 s earlier).
