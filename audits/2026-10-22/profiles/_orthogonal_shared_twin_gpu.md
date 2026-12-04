# `_orthogonal_shared_twin_gpu` (GPU twin of ``_orthogonal_shared.mean_fill_nonfinite``: the non-finite entries of an array are replaced by the mean of its finite entries (0 when)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `orthogonal_mean_fill_backend` (1000000 rows)

Device 6.92 ms per call (call returns after the result copy to the host), host kernel 6.17 ms per call; host / device = 0.89.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.019    0.005    0.019    0.005 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.004    0.001    0.004    0.001 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.024    0.006 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_shared_twin_gpu.py:87(mean_fill_nonfinite_gpu)
        4    0.000    0.000    0.024    0.006 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_shared_ktc.py:47(_dev)
        4    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `fill_nonfinite_double` | 10 | 990.25us | 21.7 % |
| `[CUDA memcpy DtoH]` | 10 | 2.2529ms | 49.3 % |
| `[CUDA memcpy HtoD]` | 10 | 1.3226ms | 29.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `fill_nonfinite_double` | 0.124867 | 16.61% | 100.00% | 100.00% | 19.217GB/s | 8.7240GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
