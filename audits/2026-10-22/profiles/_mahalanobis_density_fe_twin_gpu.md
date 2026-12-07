# `_mahalanobis_density_fe_twin_gpu` (GPU twin of ``_mahalanobis_density_fe._score_from_frozen``: one fused kernel, one thread per row, computing the Mahalanobis distance from a frozen mean and inverse covariance.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `mahalanobis_scores_backend` (1000000 rows)

Device 38.97 ms per call (call returns after the result copy to the host), host kernel 23.88 ms per call; host / device = 0.61.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       12    0.100    0.008    0.100    0.008 {built-in method cupy._core.core.array}
        4    0.028    0.007    0.028    0.007 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.007    0.002    0.137    0.034 D:\Temp\wt2\src\mlframe\feature_selection\filters\_mahalanobis_density_fe_twin_gpu.py:53(mahalanobis_scores_dev)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
        4    0.000    0.000    0.000    0.000 {built-in method numpy.empty}
        4    0.000    0.000    0.000    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_device_blocks.py:46(item_blocks)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `mahal_scores_float` | 10 | 2.8388ms | 23.8 % |
| `[CUDA memcpy HtoD]` | 30 | 2.6674ms | 67.2 % |
| `[CUDA memcpy DtoH]` | 10 | 1.0703ms | 9.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `mahal_scores_float` | 0.736027 | 98.75% | 25.00% | 93.23% | 20.447GB/s | 1.8772GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
