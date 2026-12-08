# _quantile_tied_codes_gpu (2026-12-08, GTX 1050 Ti, nvprof counters)

Codes of the columns with tied quantile edges in `quantile_bin_batched`: `sync_free_qbin_codes_block` of `_qbin_block_gpu` per column block (radix selection of the order statistics for float32, numpy lerp of the edges in double, np.unique dedup, one fused counting kernel).

`qbin_count_kept_edges` (250 columns x 30000 rows): 3.02 ms, achieved_occupancy 0.897, sm_efficiency 99.87 %, ipc 1.67, warp_execution_efficiency 100 %, gld_efficiency 56.6 % (a thread reads its column's kept edges: broadcast within a column), gst 100 %, dram_read 21.0 GB/s.
A float64 block falls back to the cub merge sort (67 % of the block's 80 ms); a float32 block takes the radix selection, so the path uploads the columns in their own dtype (`edge_double=True` keeps the edges in double).
30000 x 250 tied columns: float32 block 0.112 s, float64 block 0.168 s, host loop 0.614 s; codes equal (tests/feature_selection/gpu/test_quantile_tied_codes_gpu.py).
