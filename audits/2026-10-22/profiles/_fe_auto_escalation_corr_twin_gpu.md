# `_fe_auto_escalation_corr_twin_gpu` (GPU twin of the duplicate-operand check in ``_fe_auto_escalation._drop_duplicate_operand_pairs``: |Spearman| of each operand pair over its jointly finite rows.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `duplicate_operand_rank_corr_backend` (100000 rows)

Device 47.93 ms per call (call returns after the result copy to the host), host kernel 67.50 ms per call; host / device = 1.41.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.067    0.017    0.172    0.043 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_auto_escalation_corr_twin_gpu.py:123(duplicate_operand_rank_corr_dev)
        4    0.055    0.014    0.055    0.014 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.017    0.002    0.022    0.003 D:\Temp\wt2\src\mlframe\feature_selection\filters\_gpu_bitonic_rank.py:220(sort_rows_tiled)
        8    0.010    0.001    0.010    0.001 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\numeric.py:274(full)
       16    0.008    0.001    0.008    0.001 {built-in method cupy._core.core.array}
        8    0.005    0.001    0.024    0.003 D:\Temp\wt2\src\mlframe\feature_selection\filters\_gpu_bitonic_rank.py:186(pad_rows)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `bitonic_tile` | 340 | 258.35us | 40.4 % |
| `bitonic_stage` | 560 | 108.45us | 27.9 % |
| `rank_rows` | 20 | 1.8922ms | 17.4 % |
| `cupy_copy__float64_float64` | 40 | 131.70us | 2.4 % |
| `masked_corr_rows_double` | 10 | 512.25us | 2.4 % |
| `[CUDA memcpy HtoD]` | 40 | 516.30us | 9.5 % |
| `[CUDA memcpy DtoH]` | 10 | 2.0920us | 0.0 % |

Launches per call: 97.0 kernel launches (970 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `bitonic_stage` | 0.892143 | 96.45% | 100.00% | 99.91% | 58.708GB/s | 30.649GB/s |
| `bitonic_tile` | 0.965267 | 98.33% | 100.00% | 100.00% | 26.008GB/s | 24.058GB/s |
| `rank_rows` | 0.954579 | 98.92% | 25.66% | 98.09% | 8.4835GB/s | 3.8373GB/s |
| `masked_corr_rows_double` | 0.031228 | 98.31% | 100.00% | 25.00% | 38.906GB/s | 936.00MB/s |
| `cupy_copy__float64_float64` | 0.903992 | 97.87% | 100.00% | 100.00% | 46.005GB/s | 43.809GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
