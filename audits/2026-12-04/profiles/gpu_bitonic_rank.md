# Bitonic device sort (_gpu_bitonic_rank), 2026-12-04, GTX 1050 Ti, nvprof counters

Workload: 32 rows x 10000 values, padded to N = 16384, sorted three times.

## Global-stage network (sort_rows_global, reference)
One launch per (k, j) stage: 105 launches per sort, 315 for three sorts.
GPU time 27.4 ms for three sorts (89% of GPU time), about 7.8 ms per sort.
Counters (315 calls): achieved occupancy 0.87, SM efficiency 96%, gld 87%, gst 77% (min 29.5%).

## Tiled network (sort_rows_tiled, default)
Global stages for j >= 1024, then one shared-memory launch per k for j < 1024. 24 launches per sort.
Measured median 3.0 ms per sort (2.6x faster), bit-identical to the reference (test_bitonic_tiled_sort.py).
Counters (42 calls): achieved occupancy 0.96, SM efficiency 97.6%, gld 100%, gst 100%, shared efficiency 59%.

## Reading
- Occupancy and coalescing are fine in both versions; the tiled kernel removed the gst loss (77% to 100%).
- The remaining cost of the tiled version is shared-memory bank conflicts (shared efficiency 59%): tile[i] and tile[i + j] with j a
  multiple of 32 hit the same bank. Next measure: pad the tile index (one extra element per 32) and compare the shared efficiency
  and the median time. Not changed yet.

## Padded tile (bank-conflict hypothesis): refuted
A variant `bitonic_tile_pad` (index i + i/32) gives bit-identical results, but shared efficiency stays at 59.2% and the median time is
3.06 ms against 2.99 ms for `bitonic_tile`. The padding does not change the conflict pattern, so the limiter is elsewhere. The padded
kernel is kept as a version, not the default; `sort_rows_tiled` uses `bitonic_tile`.

## uint64 sort (32 rows x 16384)
Global 7.94 ms, tiled 2.51 ms (3.2x faster). `sort_u64_rows` is the tiled version; `sort_u64_rows_global` is the reference.
