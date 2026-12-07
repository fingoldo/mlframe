# `_oof_cell2d_fe_twin_gpu` (GPU twin of ``_oof_cell2d_fe._cells``: the 2-D cell index of every row from the two edge sets, ``ia * (len(eb) + 1) + ib``, with ``-1`` where either value)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `cells2d_backend` (10000000 rows)

Device 120.69 ms per call (call returns after the result copy to the host), host kernel 99.83 ms per call; host / device = 0.83.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       16    0.349    0.022    0.349    0.022 {built-in method cupy._core.core.array}
        4    0.143    0.036    0.143    0.036 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.493    0.123 D:\Temp\wt2\src\mlframe\feature_selection\filters\_oof_cell2d_fe_twin_gpu.py:76(cells_gpu)
       16    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
       20    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\_internal.py:250(__init__)
        4    0.000    0.000    0.493    0.123 D:\Temp\wt2\src\mlframe\feature_selection\filters\_oof_cell2d_fe_ktc.py:22(_dev)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `cells_double` | 10 | 3.8261ms | 6.8 % |
| `[CUDA memcpy HtoD]` | 40 | 6.6910ms | 47.4 % |
| `[CUDA memcpy DtoH]` | 10 | 25.829ms | 45.8 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cells_double` | 0.914772 | 98.97% | 64.07% | 93.99% | 44.262GB/s | 21.415GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
