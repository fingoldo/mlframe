# `_composite_group_agg_fe_twin_gpu` (GPU twin of ``_composite_group_agg_fe.composite_residuals``: per-row z-score by group and ratio to the group denominator, non-finite results replaced as the host does.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `composite_residuals_backend` (1000000 rows)

Device 18.32 ms per call (call returns after the result copy to the host), host kernel 4.56 ms per call; host / device = 0.25.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.029    0.007    0.029    0.007 D:\ProgramData\anaconda3\Lib\site-packages\numpy\lib\shape_base.py:612(column_stack)
        8    0.025    0.003    0.025    0.003 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       20    0.011    0.001    0.011    0.001 {built-in method cupy._core.core.array}
        4    0.008    0.002    0.074    0.019 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ktc_entry.py:47(_sweep_device)
        4    0.000    0.000    0.037    0.009 D:\Temp\wt2\src\mlframe\feature_selection\filters\_composite_group_agg_fe_twin_gpu.py:76(composite_residuals_dev)
       28    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\_internal.py:250(__init__)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `composite_residuals` | 10 | 722.39us | 9.3 % |
| `[CUDA memcpy DtoH]` | 20 | 2.2027ms | 56.7 % |
| `[CUDA memcpy HtoD]` | 50 | 529.42us | 34.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `composite_residuals` | 0.480017 | 99.29% | 60.44% | 100.00% | 23.598GB/s | 21.208GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
