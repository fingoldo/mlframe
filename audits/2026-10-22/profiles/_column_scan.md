# _column_scan.column_scan (one-pass finite / min / max of a block of columns), nvprof, GTX 1050 Ti (cc 6.1), 2026-11-27

Kernel: one thread per (column, chunk of 256 rows); a warp reads consecutive columns of one row of the row-major `(n, b)` block (coalesced); `part_lo/part_hi/part_bad` per chunk, reduced by three
cupy reductions over the chunk axis. Shape of the measurement: 500000 rows x 64 float32 columns (122 MB), 21 launches.

| metric | value |
|---|---|
| kernel time | 1.44 ms (min 1.31, max 2.02) |
| DRAM read throughput | 87.5 / 91.9 GB/s (peak of the card about 112 GB/s: 78-82 percent of the roofline) |
| achieved occupancy | 0.75-0.84 |
| global load efficiency | 100 percent |
| scan + partial reduce per call (wall, synchronised) | 4.2 ms for 122 MB |

Reading: the kernel is at the memory roofline of what it must read (the block once); nothing is left to gain inside it. What costs on host-resident columns is outside it: the row-wise gather of the columns
out of the host matrix and the host-to-device copy (0.6 s for 405 columns of 500000 rows), against 0.11-0.13 s of the parallel host kernel `_scan_matrix_njit` that reads the same matrix once at 6-7 GB/s.
The KTC entry `column_scan_backend` is swept in two placements for that reason (host columns; one device matrix): host-resident data go to the host kernel from 2 million elements, device-resident data
(a device-side stage's block) always scan on the device (800 MB in about 10 ms against a read-back and a host pass).
