# `_group_distance_fe_twin_gpu` (GPU twins of the group-distance statistics of ``_group_distance_fe``: the KL divergence of a group's bin counts from the global histogram, and the per-group Wasserstein-1 distance to the sorted global column.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `group_kl_backend` (100000 rows)

Device 44.30 ms per call (call returns after the result copy to the host), host kernel 46.33 ms per call; host / device = 1.05.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.101    0.013    0.102    0.013 {built-in method cupy._core.core.array}
        4    0.072    0.018    0.072    0.018 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.175    0.044 D:\Temp\wt2\src\mlframe\feature_selection\filters\_group_distance_fe_twin_gpu.py:191(kl_from_bin_counts_dev)
        4    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
        4    0.000    0.000    0.175    0.044 D:\Temp\wt2\src\mlframe\feature_selection\filters\_group_distance_fe_ktc.py:52(_kl_dev)
       12    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\_internal.py:250(__init__)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `kl_from_bin_counts` | 10 | 14.202ms | 61.8 % |
| `[CUDA memcpy HtoD]` | 20 | 4.3048ms | 37.5 % |
| `[CUDA memcpy DtoH]` | 10 | 150.18us | 0.7 % |
| `[CUDA memset]` | 10 | 8.7480us | 0.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `kl_from_bin_counts` | 0.739573 | 98.31% | 100.00% | 14.01% | 5.4849GB/s | 593.11MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Entry `group_wasserstein1_backend` (4000000 rows)

Device 2347.66 ms per call (call returns after the result copy to the host), host kernel 992.73 ms per call; host / device = 0.42.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    9.295    2.324    9.295    2.324 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.056    0.014    9.410    2.352 D:\Temp\wt2\src\mlframe\feature_selection\filters\_group_distance_fe_ktc.py:85(_w1_dev)
       20    0.041    0.002    0.041    0.002 {built-in method cupy._core.core.array}
        4    0.011    0.003    0.015    0.004 D:\Temp\wt2\src\mlframe\feature_selection\filters\_gpu_bitonic_rank.py:249(sort_u64_rows_tiled)
      320    0.001    0.000    0.005    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_twin_launch.py:11(threads_for)
      320    0.001    0.000    0.003    0.000 D:\Upd\Programming\PythonCodeRepository\pyutilz\src\pyutilz\performance\gpu_hw_launch.py:258(block_size_for)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `group_w1` | 10 | 2.17418s | 94.0 % |
| `wasserstein_keys` | 10 | 47.990ms | 2.1 % |
| `bitonic_stage_u64` | 780 | 553.38us | 1.9 % |
| `bitonic_tile_u64` | 220 | 1.1939ms | 1.1 % |
| `cupy_getitem_mask` | 20 | 875.13us | 0.1 % |
| `cupy_scan_naive` | 60 | 205.60us | 0.1 % |
| `cupy_copy__int64_int32` | 10 | 629.19us | 0.0 % |
| `cupy_bsum_shfl` | 40 | 111.10us | 0.0 % |
| `cupy_copy__uint_uint64` | 10 | 402.16us | 0.0 % |
| `cupy_isfinite__float64_bool` | 10 | 378.18us | 0.0 % |
| `[CUDA memcpy HtoD]` | 30 | 5.3503ms | 0.7 % |
| `[CUDA memcpy DtoH]` | 30 | 1.1160us | 0.0 % |
| `[CUDA memset]` | 10 | 672ns | 0.0 % |

Launches per call: 117.0 kernel launches (1170 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `wasserstein_keys` | 0.961853 | 98.63% | 26.61% | 79.10% | 27.786GB/s | 1.0236GB/s |
| `cupy_copy__int64_int32` | 0.883561 | 99.24% | 50.00% | 100.00% | 61.378GB/s | 30.236GB/s |
| `cupy_getitem_mask` | 0.915117 | 98.65% | 100.00% | 99.60% | 57.736GB/s | 34.204GB/s |
| `cupy_scan_naive` | 0.599299 | 47.69% | 79.66% | 99.78% | 9.0670GB/s | 28.384GB/s |
| `group_w1` | 0.618377 | 83.51% | 41.28% | 0.00% | 2.8986GB/s | 374.23MB/s |
| `cupy_copy__uint_uint64` | 0.844055 | 99.06% | 0.00% | 100.00% | 1.3219GB/s | 88.984GB/s |
| `cupy_isfinite__float64_bool` | 0.868166 | 99.06% | 50.00% | 100.00% | 81.301GB/s | 10.622GB/s |
| `cupy_bsum_shfl` | 0.540558 | 66.83% | 49.99% | 12.50% | 27.439GB/s | 2.2283GB/s |
| `bitonic_stage_u64` | 0.899903 | 98.66% | 100.00% | 99.59% | 61.077GB/s | 30.398GB/s |
| `bitonic_tile_u64` | 0.968053 | 98.96% | 100.00% | 99.64% | 30.669GB/s | 28.785GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
