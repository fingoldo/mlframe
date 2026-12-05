# `_orthogonal_meta_scorer_fe_twin_gpu` (GPU twins of ``_orthogonal_meta_scorer_fe._pearson_columns`` and ``_dcor_proxy_columns``: the Pearson r of every column with a target, and the per-column maximum of the absolute Spearman and the absolute Pearson of ``|x - mean(x)|``.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `dcor_proxy_columns_backend` (100000 rows)

Device 39.28 ms per call (call returns after the result copy to the host), host kernel 201.51 ms per call; host / device = 5.13.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.112    0.028    0.113    0.028 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.018    0.002    0.026    0.003 D:\Temp\wt2\src\mlframe\feature_selection\filters\_gpu_bitonic_rank.py:220(sort_rows_tiled)
       12    0.013    0.001    0.014    0.001 {built-in method cupy._core.core.array}
      248    0.004    0.000    0.006    0.000 D:\Upd\Programming\PythonCodeRepository\pyutilz\src\pyutilz\performance\gpu_hw_launch.py:258(block_size_for)
      248    0.002    0.000    0.009    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_twin_launch.py:11(threads_for)
       16    0.002    0.000    0.002    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_manipulation\basic.py:12(copyto)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `bitonic_tile` | 340 | 401.10us | 37.9 % |
| `bitonic_stage` | 560 | 164.26us | 25.6 % |
| `rank_rows` | 20 | 2.5485ms | 14.2 % |
| `cupy_copy__float64_float64` | 50 | 378.66us | 5.3 % |
| `pearson_rows` | 20 | 647.31us | 3.6 % |
| `abs_centered` | 10 | 414.29us | 1.1 % |
| `cupy_copy__float_float64` | 20 | 93.542us | 0.5 % |
| `cupy_copy__int_int32` | 20 | 1.4220us | 0.0 % |
| `combine_best` | 10 | 2.0860us | 0.0 % |
| `[CUDA memcpy HtoD]` | 30 | 1.4179ms | 11.8 % |
| `[CUDA memcpy DtoH]` | 10 | 1.2030us | 0.0 % |

Launches per call: 105.0 kernel launches (1050 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_copy__int_int32` | 0.015622 | 4.92% | 0.00% | 56.25% | 7.7710GB/s | 395.02MB/s |
| `bitonic_stage` | 0.877687 | 91.78% | 100.00% | 99.91% | 59.664GB/s | 31.129GB/s |
| `bitonic_tile` | 0.950451 | 94.29% | 100.00% | 99.57% | 26.732GB/s | 24.620GB/s |
| `rank_rows` | 0.954620 | 97.79% | 25.66% | 96.83% | 8.5448GB/s | 3.9942GB/s |
| `pearson_rows` | 0.082972 | 97.32% | 100.00% | 25.00% | 43.764GB/s | 668.28MB/s |
| `abs_centered` | 0.332458 | 94.34% | 100.00% | 100.00% | 62.339GB/s | 29.185GB/s |
| `combine_best` | 0.015625 | 5.62% | 100.00% | 100.00% | 4.5528GB/s | 534.85MB/s |
| `cupy_copy__float64_float64` | 0.855070 | 92.09% | 70.00% | 100.00% | 67.785GB/s | 24.087GB/s |
| `cupy_copy__float_float64` | 0.817341 | 81.64% | 0.00% | 100.00% | 4.0370GB/s | 86.597GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
