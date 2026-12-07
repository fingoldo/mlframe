# `_temporal_agg_fe_twin_gpu` (GPU twin of ``_temporal_agg_fe._expanding_stat_past_only_njit``: the expanding stat over the strict past of each entity.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `expanding_stat_backend` (1000000 rows)

Device 22.32 ms per call (call returns after the result copy to the host), host kernel 11.57 ms per call; host / device = 0.52.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.045    0.011    0.045    0.011 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.014    0.003    0.041    0.010 D:\Temp\wt2\src\mlframe\feature_selection\filters\_temporal_agg_fe_twin_gpu.py:74(expanding_stat_past_only_dev)
        4    0.014    0.003    0.014    0.003 {method 'argsort' of 'numpy.ndarray' objects}
       12    0.009    0.001    0.009    0.001 {built-in method cupy._core.core.array}
        4    0.003    0.001    0.044    0.011 D:\Temp\wt2\src\mlframe\feature_selection\filters\_temporal_agg_fe_ktc.py:26(_dev)
        4    0.003    0.001    0.003    0.001 {method 'reduce' of 'numpy.ufunc' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `expanding_stat_past_double` | 10 | 7.7209ms | 59.7 % |
| `cupy_scatter_update` | 10 | 255.82us | 2.0 % |
| `cupy_take` | 10 | 245.02us | 1.9 % |
| `[CUDA memcpy HtoD]` | 30 | 846.91us | 19.6 % |
| `[CUDA memcpy DtoH]` | 10 | 2.1707ms | 16.8 % |

Launches per call: 3.0 kernel launches (30 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `expanding_stat_past_double` | 0.105499 | 16.65% | 25.01% | 25.00% | 2.8741GB/s | 990.51MB/s |
| `cupy_take` | 0.898003 | 98.13% | 100.00% | 100.00% | 61.507GB/s | 29.223GB/s |
| `cupy_scatter_update` | 0.674992 | 99.09% | 100.00% | 100.00% | 61.833GB/s | 29.955GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
