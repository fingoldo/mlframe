Written for: the maintainers reviewing the 24-hour CUDA kernel profiling task.

# _target_encoding_order_stats_twin_gpu, profile 2026-12-04

Hotspot: select_keys bisected the int64 key space (about 64 full passes over n, one block per target each: low occupancy,
and each pass rereads the whole column). With data already on the device the wall was the same (113 ms at n=1e6), so the
cost is the bisection itself, not the transfer.

Change: one device sort of the keys; the k-th sorted key is the k-th order statistic (ties included). The bisection is kept
as _select_keys_bisect (reference).

Wall per call, all seven stats, median of 5 (device includes the upload of y from host):
- n=1e5: before 21.0 ms, after 2.8 ms, host 5.2 ms
- n=1e6: before 116.9 ms, after 9.3 ms, host 67.1 ms
- n=1e7: before 864.7 ms, after 83.0 ms, host 648.8 ms

Max abs error vs host global_order_stats: 1e-16 at all sizes. Sort-based and bisection keys equal (tested with ties).
Tests: test_target_encoding_order_stats_twin.py (2 passed); test_target_encoding_select_keys_sort.py.
KTC: the device now wins from about 1e5 rows; a sweep entry is the next step (not yet registered).
