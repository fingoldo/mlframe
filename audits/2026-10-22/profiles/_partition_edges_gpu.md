# _partition_edges_gpu / _partition_codes_gpu (device quantile edges and edge codes of categorize_dataset), nvprof, GTX 1050 Ti (cc 6.1), 2026-11-27

Shape of the measurement: 500000 rows x 300 float32 columns (600 MB, column-major as the fit hands it), rice_capped (48 bins), `D:/Temp/exp/prof_partition.py`, CUDA 11.8 nvprof.

Edges (`quantile_order_stats_device`): per column block, 64-bit keys `column | order-preserving value bits | row id`, ONE `cp.sort`, the two order statistics per quantile gathered by row id, the distinct count of each
column read off the sorted keys; the edges are made on the host with numpy's `_lerp`. Codes (`edge_codes` RawKernel): one block row per column, the column's edges in shared memory, a binary search per value.

| metric | value |
|---|---|
| GPU time of the edges pass | 86 percent in cub `DeviceRadixSortOnesweep` (2.63 s over 24 launches of the whole script, 4 blocks of 75 columns per call), 2 percent in the key-building elementwise kernels (or / xor / shifts, 0.2 s) |
| `edge_codes` achieved occupancy | 0.96 |
| `edge_codes` global load efficiency | 99.4 percent |
| `edge_codes` global store efficiency | 81-100 percent (mean 95.6) |
| `edge_codes` DRAM read / write throughput | 8-25 / 1.7-5 GB/s (a launch is short; a binary search over 47 shared-memory edges per value is compute and shared-memory bound, not DRAM bound) |
| wall per call, synchronised (500000 x 300) | edges 0.77 s, codes 0.36 s (host builder: 1.7 s of waiting on 8 pool threads at 200000 x 300; host searchsorted 0.46 s) |

Reading: the edges pass is the radix sort of the data, which is the work itself; the elementwise key packing around it is a tenth and could be one fused kernel (not done). `edge_codes` has no inefficiency a counter shows
(full occupancy, coalesced loads); its time is the H2D of the float32 block and the D2H of the codes. KTC: `partition_edges_backend` and `partition_codes_backend` (host / device, residency host-in host-out),
both tuned on this host (device from the smallest swept size, `max_abs_diff` 0.0: the edges and codes equal the host's bit for bit).
