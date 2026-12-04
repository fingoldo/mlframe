# `_periodic_fe_twin_gpu` (GPU twin of ``_periodic_fe.apply_modular``: the residue ``x mod period`` (``op='mod'``), ``sin`` or ``cos`` of its phase (``op='sin'``,)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `apply_modular_backend` (4000000 rows)

Device 19.62 ms per call (call returns after the result copy to the host), host kernel 31.94 ms per call; host / device = 1.63.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.054    0.013    0.054    0.013 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.011    0.003    0.011    0.003 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.065    0.016 D:\Temp\wt2\src\mlframe\feature_selection\filters\_periodic_fe_twin_gpu.py:75(apply_modular_gpu)
        4    0.000    0.000    0.065    0.016 D:\Temp\wt2\src\mlframe\feature_selection\filters\_periodic_fe_ktc.py:24(_dev)
        4    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `modular_float` | 10 | 3.8050ms | 26.4 % |
| `[CUDA memcpy HtoD]` | 10 | 5.3129ms | 36.9 % |
| `[CUDA memcpy DtoH]` | 10 | 5.2894ms | 36.7 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `modular_float` | 0.904655 | 99.38% | 78.57% | 97.35% | 9.7642GB/s | 4.1467GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
