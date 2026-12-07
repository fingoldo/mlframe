# `_lof_fe_twin_gpu` (GPU twin of ``_lof_fe.lof_scores``: the Local Outlier Factor as three fused kernels, with no ``n x n`` distance matrix on the device.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `lof_fit_reference_backend` (6000 rows)

Device 29.64 ms per call (call returns after the result copy to the host), host kernel 59.80 ms per call; host / device = 2.02.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.116    0.015    0.116    0.015 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.001    0.000 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.001    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_lof_fe_twin_gpu.py:98(_knn_lrd)
        4    0.000    0.000    0.118    0.030 D:\Temp\wt2\src\mlframe\feature_selection\filters\_lof_fe_twin_gpu.py:111(lof_fit_reference_dev)
        8    0.000    0.000    0.000    0.000 {method 'astype' of 'numpy.ndarray' objects}
       16    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `lof_knn_double` | 10 | 28.891ms | 99.7 % |
| `lof_lrd_double` | 10 | 51.942us | 0.2 % |
| `[CUDA memcpy HtoD]` | 10 | 35.436us | 0.1 % |
| `[CUDA memcpy DtoH]` | 20 | 7.6960us | 0.1 % |

Launches per call: 2.0 kernel launches (20 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `lof_lrd_double` | 0.477405 | 89.86% | 20.88% | 100.00% | 67.784GB/s | 4.3468GB/s |
| `lof_knn_double` | 0.479623 | 98.03% | 25.00% | 12.95% | 19.481GB/s | 16.701GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Entry `lof_scores_backend` (12000 rows)

Device 80.45 ms per call (call returns after the result copy to the host), host kernel 225.42 ms per call; host / device = 2.80.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.321    0.080    0.321    0.080 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.001    0.000 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.001    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_lof_fe_twin_gpu.py:98(_knn_lrd)
        4    0.001    0.000    0.325    0.081 D:\Temp\wt2\src\mlframe\feature_selection\filters\_lof_fe_twin_gpu.py:130(lof_scores_dev)
        4    0.000    0.000    0.000    0.000 {built-in method numpy.ascontiguousarray}
       20    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `lof_knn_double` | 10 | 79.722ms | 99.7 % |
| `lof_lrd_double` | 10 | 117.87us | 0.1 % |
| `lof_score_float` | 10 | 72.057us | 0.1 % |
| `[CUDA memcpy HtoD]` | 10 | 64.464us | 0.1 % |
| `[CUDA memcpy DtoH]` | 10 | 7.7560us | 0.0 % |

Launches per call: 3.0 kernel launches (30 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `lof_lrd_double` | 0.952078 | 95.84% | 20.86% | 100.00% | 80.456GB/s | 3.8792GB/s |
| `lof_knn_double` | 0.634356 | 91.53% | 25.00% | 9.29% | 17.824GB/s | 13.381GB/s |
| `lof_score_float` | 0.929126 | 92.48% | 19.29% | 100.00% | 24.659GB/s | 8.2674GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
