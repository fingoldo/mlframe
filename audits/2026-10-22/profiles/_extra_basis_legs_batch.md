# _extra_basis_legs_batch (2026-12-08, GTX 1050 Ti, nvprof counters)

Orchestrates the fixed-grid Fourier legs of `generate_extra_basis_features` in blocks (<= 256 MB of output): `fourier_block_cuda` when `fourier_block_backend` prefers it, else `fourier_block_host`.

Kernel `fourier_block`, 256 names x 100000 rows float32, one launch, 5.20 ms:
achieved_occupancy 0.890, sm_efficiency 99.93 %, ipc 3.31, warp_execution_efficiency 99.29 %, gld_efficiency 44.3 % (one source read per name, shared by the names of a source), gst_efficiency 100 %, dram_read_throughput 19.2 GB/s. The kernel is sin/cos-bound (ipc 3.3), not memory-bound.
Launches per call: 1 per block of names (previously about 3 numpy passes and a std per leg on the host, one Python call per column and frequency).
Equivalence: tests/feature_selection/fe/test_extra_basis_legs_batch.py (device and numba twin against the numpy chain, atol 2e-5).
Fit effect, 100000 x 500: 128.3 and 129.5 s against 132.0 to 140.7 s before (noise of the box is of the same size).
