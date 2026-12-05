# `_fe_interaction_prerank_twin_gpu` (GPU twin of ``_fe_interaction_prerank._abs_col_corr``: ``|Pearson corr|`` between every column of ``M`` (n, p) and the vector ``v`` (n,).)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `abs_col_corr_backend` (500000 rows)

Device 298.58 ms per call (call returns after the result copy to the host), host kernel 42.60 ms per call; host / device = 0.14.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    1.125    0.281    1.125    0.281 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.060    0.007    0.060    0.007 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.062    0.015 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_interaction_prerank_twin_gpu.py:66(abs_col_corr_dev)
        4    0.000    0.000    1.187    0.297 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ktc_entry.py:47(_sweep_device)
        4    0.000    0.000    0.000    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_device_blocks.py:46(item_blocks)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `abs_col_corr_double` | 10 | 256.97ms | 92.0 % |
| `[CUDA memcpy HtoD]` | 20 | 11.195ms | 8.0 % |
| `[CUDA memcpy DtoH]` | 10 | 1.0490us | 0.0 % |
| `[CUDA memset]` | 10 | 662ns | 0.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `abs_col_corr_double` | 0.015625 | 16.55% | 91.67% | 0.11% | 2.7021GB/s | 56.644MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
