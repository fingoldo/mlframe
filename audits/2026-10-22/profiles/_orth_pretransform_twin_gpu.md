# `_orth_pretransform_twin_gpu` (GPU twin of `apply_orth_pre_transform` over a block of source columns)

Measured 2026-12-05, GTX 1050 Ti (4 GB, 112 GB/s, sm_61). Kernel `orth_pretransform_float`, 100 source columns x 4 variants (raw, log_abs, sqrt_abs, tanh) = 400 outputs at 100000 rows.

Device 4.77 ms per call (40M values written, 33.6 GB/s of written values), one launch per column block. The routing host path built each pre-transformed column as its own double vector and uploaded the
stacked matrix; the kernel takes the source columns only (a quarter of the bytes at four variants) and writes the `(n, K)` matrix the basis kernels read. The 32 x 32 tile goes through shared memory,
so source rows are read and `(n, K)` rows are written coalesced; the spec of the tile's 32 outputs is staged in shared memory once per block (global load efficiency 68.5 % to 100 % by that change, 5.44 to 4.77 ms).

### nvprof metrics of the kernel (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `orth_pretransform_float` | 0.970 | 95.58% | 100.00% | 98.38% | 11.2 GB/s | 37.5 GB/s |

Device peak 112 GB/s. Read plus write is 49 GB/s: the log and tanh forms in float take the rest of the time, the kernel is not bandwidth-bound.

Launches per call: 1.0 (the std of the outputs, for the constant test, is one reduction launch).

Dispatch: the routing device path is itself chosen by the `basis_cells` tuner entry (`use_device_cells`); this kernel is the pre-transform stage of that path and has no entry of its own.
