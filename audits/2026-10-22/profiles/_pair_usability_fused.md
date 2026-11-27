# _pair_usability_fused.pair_corr_fused (float32 pair-usability |corr| of every form of a pair in one warp), nvprof, GTX 1050 Ti (cc 6.1), 2026-11-27

Shape of the measurement: 20000 pairs x 5 pair forms x 30000 rows, 300 float32 operand rows, CUDA 11.8 nvprof, `D:/Temp/exp/prof_fused.py`.

Kernel: one warp per PAIR (the generic warp kernel `_kernel_warp` has one warp per (pair, form)); each of the two passes (mean, centred moments) loads the `y`, `x0`, `x1` triple of a row once and evaluates all `NF` forms from it, per-form counts and sums in registers (unrolled), shuffle reductions as the generic kernel's. Same per-lane strided partial sums in the same order, so the values equal the generic kernel's.

| metric | value |
|---|---|
| kernel time | 146.7 ms per launch (141.9 - 155.2) for 1.5e10 element-forms |
| generic warp kernel, same shapes (wall, synchronised) | 3.4 - 3.7 times slower: 150000 pairs x 5 forms x 30000 rows 4.17 s against 1.15 s; 40000 pairs 1.11 s against 0.32 s; 20000 pairs x 100000 rows 2.04 s against 0.56 s |
| achieved occupancy | 0.56 |
| global load efficiency | 99.99 percent (a warp reads consecutive elements of three rows) |
| executed IPC | 2.97 |
| DRAM read throughput | 45.7 - 53.6 GB/s (of about 112): not memory bound, the rows of a pair are shared through L2 (65 GB/s of L2 reads) |
| global store efficiency | 12.5 percent (lane 0 writes the NF results of a pair: a few bytes per pair, nothing to gain) |
| maximum absolute difference to the generic kernel | 0.0 over every pair and form in the equality sweep (5000 - 100000 rows, 300 - 40000 pairs) |

Reading: the loads per element of a pair fell five times (3 loads for all 5 forms against 3 per form per pass), which was what the generic kernel was bound by (L2 traffic of 24 bytes per element-form); the fused kernel
runs at IPC 2.97, i.e. it is now bound by the form arithmetic (two divisions and a few multiplies per form and element), not by memory. Occupancy 0.56 is limited by registers (the per-form counters). Not tried: splitting
the two divisions of the ratio forms into one reciprocal (changes the last bit, so not bit-equal). Selected by default for float32; `MLFRAME_USABILITY_CORR_KERNEL=warp` keeps the generic kernel, and a launch failure falls back to it.
