# pair residual screen: nvprof counters (2026-12-03, GTX 1050 Ti, sm_61)

Harness: `score_pairs_gpu` on n = 10000 rows, 40 bin-code columns with 8 bins, 780 pairs (one block per pair), 15 timed calls after 3 warm-up.
Wall per call (no profiler): median 4.40 ms, min 4.19 ms.

| kernel | achieved occupancy | gld efficiency | shared efficiency |
|---|---|---|---|
| pair_residual_t | 0.72 | 82% | 5.3% |

Reading: occupancy is not the limit. The shared-efficiency figure comes from the per-cell `atomicAdd` into 64 shared cells (sum and count),
where the rows of a warp hit the same cell and serialize. Pascal (sm_61) has no warp-match intrinsic, so the cheap fix of aggregating equal
cells inside a warp is not available. Candidate levers, not yet tried: a per-warp private table (8 warps x 64 cells, 8 KB), which removes
the cross-warp contention but not the in-warp one; or a fixed-point accumulation in one 64-bit word per cell to halve the atomics.

## Tried and rejected: one shared table per warp

Eight private (sum, count) tables per block, summed when the cell means are formed (integer sums are exact modulo 2^64, so the result is
unchanged; the parity tests pass). Median 4.42 ms against 4.40 ms: no gain, so the contention between warps was not the limit. The
remaining cost is the row reads through `row_of` (gld 82%) and the serialization of rows of one warp on the same cell. The change is not in the tree.

## Tried and rejected: host-side row permutation instead of the device gather

Permuting the code rows on the host (`Q[used][:, perm]`) so that the kernel reads row i directly, dropping the `row_of` gather: parity
tests pass, but the median is 7.52 ms against 4.40 ms. The host fancy-index copy costs more than the device gather it removes. Reverted.
