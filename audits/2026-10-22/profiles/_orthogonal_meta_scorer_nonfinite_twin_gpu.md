# `_orthogonal_meta_scorer_nonfinite_twin_gpu` (GPU twin of the per-column loop in ``_orthogonal_meta_scorer_fe`` for columns with a missing value: the pairwise-complete Spearman and the Pearson of ``|x - mean(x)|`` against the target.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `nonfinite_column_scores_backend` (200000 rows)

Device 167.58 ms per call (call returns after the result copy to the host), host kernel 183.61 ms per call; host / device = 1.10.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       36    0.338    0.009    0.338    0.009 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.162    0.040    0.639    0.160 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_meta_scorer_nonfinite_twin_gpu.py:105(nonfinite_column_scores_dev)
        4    0.047    0.012    0.047    0.012 D:\ProgramData\anaconda3\Lib\site-packages\numpy\lib\shape_base.py:612(column_stack)
       24    0.029    0.001    0.030    0.001 {built-in method cupy._core.core.array}
        8    0.024    0.003    0.024    0.003 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\numeric.py:274(full)
        8    0.018    0.002    0.025    0.003 D:\Temp\wt2\src\mlframe\feature_selection\filters\_gpu_bitonic_rank.py:220(sort_rows_tiled)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `rank_rows` | 20 | 15.266ms | 31.9 % |
| `bitonic_tile` | 360 | 724.14us | 27.2 % |
| `bitonic_stage` | 720 | 286.21us | 21.5 % |
| `cupy_copy__float64_float64` | 170 | 166.37us | 3.0 % |
| `masked_corr_rows_double` | 20 | 1.0851ms | 2.3 % |
| `cupy_nanmean` | 10 | 1.2049ms | 1.3 % |
| `[CUDA memcpy HtoD]` | 60 | 1.6539ms | 10.4 % |
| `[CUDA memcpy DtoH]` | 90 | 265.81us | 2.5 % |
| `[CUDA memset]` | 10 | 867ns | 0.0 % |

Launches per call: 130.0 kernel launches (1300 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `bitonic_stage` | 0.897010 | 98.65% | 100.00% | 99.92% | 59.133GB/s | 31.740GB/s |
| `bitonic_tile` | 0.970220 | 99.05% | 100.00% | 99.80% | 26.011GB/s | 24.258GB/s |
| `rank_rows` | 0.968031 | 98.42% | 25.62% | 85.07% | 41.603GB/s | 1.4643GB/s |
| `masked_corr_rows_double` | 0.041747 | 96.58% | 94.81% | 21.88% | 47.701GB/s | 1.0026GB/s |
| `cupy_nanmean` | 0.249919 | 16.61% | 100.00% | 100.00% | 12.533GB/s | 425.41MB/s |
| `cupy_copy__float64_float64` | 0.724217 | 80.78% | 64.71% | 94.12% | 51.754GB/s | 38.122GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
