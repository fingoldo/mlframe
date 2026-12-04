# `_mi_greedy_fe_twin_gpu` (GPU twin of the binary transforms of ``_mi_greedy_fe.BINARY_TRANSFORMS``: every binary form of a column pair in one fused launch.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `binary_transform_backend` (10000000 rows)

Device 35.42 ms per call (call returns after the result copy to the host), host kernel 73.09 ms per call; host / device = 2.06.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.090    0.022    0.090    0.022 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       12    0.037    0.003    0.037    0.003 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.039    0.010 D:\Temp\wt2\src\mlframe\feature_selection\filters\_mi_greedy_fe_twin_gpu.py:66(binary_transforms_dev)
        8    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
        4    0.000    0.000    0.039    0.010 D:\Temp\wt2\src\mlframe\feature_selection\filters\_mi_greedy_fe_ktc.py:57(_dev)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `bin_transforms_float` | 10 | 1.5989ms | 6.0 % |
| `[CUDA memcpy HtoD]` | 30 | 4.4911ms | 50.9 % |
| `[CUDA memcpy DtoH]` | 10 | 11.411ms | 43.1 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `bin_transforms_float` | 0.877411 | 99.80% | 90.28% | 100.00% | 57.541GB/s | 27.981GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
