# `_target_encoding_fe_twin_gpu` (GPU twin of ``_target_encoding_fe._per_cat_centered_moments_njit``: per-category ``(cnt, mean, m2, m3, m4)`` of a target column in two fused launches.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `target_encoding_moments_backend` (1000000 rows)

Device 4.10 ms per call (call returns after the result copy to the host), host kernel 3.66 ms per call; host / device = 0.89.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.007    0.001    0.007    0.001 {built-in method cupy._core.core.array}
        4    0.007    0.002    0.007    0.002 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.009    0.002 D:\Temp\wt2\src\mlframe\feature_selection\filters\_target_encoding_fe_twin_gpu.py:62(per_cat_centered_moments_dev)
        4    0.001    0.000    0.001    0.000 {built-in method cupy._core._routines_manipulation.concatenate_method}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_sorting\search.py:177(where)
       20    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `te_centered_double` | 10 | 337.14us | 10.5 % |
| `te_sums_double` | 10 | 236.43us | 7.4 % |
| `cupy_copy__float64_float64` | 50 | 1.2160us | 0.2 % |
| `cupy_true_divide__float64_float64_float64` | 10 | 2.0830us | 0.1 % |
| `cupy_greater__float64_float_bool` | 10 | 1.4680us | 0.1 % |
| `cupy_where__bool_float64_float_float64` | 10 | 1.2670us | 0.0 % |
| `cupy_copy__bool_bool` | 10 | 1.2440us | 0.0 % |
| `cupy_maximum__float64_float_float64` | 10 | 1.2220us | 0.0 % |
| `[CUDA memcpy HtoD]` | 20 | 1.3030ms | 81.2 % |
| `[CUDA memset]` | 50 | 1.9590us | 0.3 % |
| `[CUDA memcpy DtoH]` | 10 | 7.4330us | 0.2 % |

Launches per call: 12.0 kernel launches (120 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_where__bool_float64_float_float64` | 0.082799 | 26.26% | 99.68% | 99.90% | 10.505GB/s | 150.42MB/s |
| `cupy_greater__float64_float_bool` | 0.081674 | 33.37% | 99.90% | 97.95% | 7.0459GB/s | 0.00000B/s |
| `cupy_maximum__float64_float_float64` | 0.081853 | 30.04% | 99.90% | 99.90% | 4.6527GB/s | 0.00000B/s |
| `te_sums_double` | 0.760058 | 98.96% | 100.00% | 0.00% | 65.070GB/s | 380.48MB/s |
| `cupy_copy__bool_bool` | 0.082435 | 23.36% | 97.95% | 97.95% | 4.9971GB/s | 18.473MB/s |
| `cupy_true_divide__float64_float64_float64` | 0.077881 | 28.61% | 99.90% | 99.90% | 8.7305GB/s | 323.80MB/s |
| `te_centered_double` | 0.738001 | 99.23% | 51.80% | 0.00% | 46.096GB/s | 335.90MB/s |
| `cupy_copy__float64_float64` | 0.081549 | 29.34% | 99.90% | 93.19% | 8.1408GB/s | 1.9451GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
