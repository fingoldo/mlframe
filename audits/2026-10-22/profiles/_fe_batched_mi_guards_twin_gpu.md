# `_fe_batched_mi_guards_twin_gpu` (GPU twin of the range check of ``_fe_batched_mi_guards._assert_codes_in_range``: the minimum and maximum of an integer code column.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `code_range_backend` (10000000 rows)

Device 50.71 ms per call (call returns after the result copy to the host), host kernel 1.80 ms per call; host / device = 0.04.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.176    0.022    0.177    0.022 {built-in method cupy._core.core.array}
        4    0.022    0.005    0.022    0.005 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.199    0.050 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_batched_mi_guards_twin_gpu.py:71(code_range_dev)
        4    0.000    0.000    0.199    0.050 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_batched_mi_guards_ktc.py:41(_dev)
        4    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
       12    0.000    0.000    0.000    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_batched_mi_guards_twin_gpu.py:86(<genexpr>)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `code_range` | 10 | 927.54us | 6.7 % |
| `[CUDA memcpy HtoD]` | 20 | 6.4632ms | 93.3 % |
| `[CUDA memcpy DtoH]` | 10 | 931ns | 0.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `code_range` | 0.961011 | 94.09% | 100.00% | 0.00% | 93.546GB/s | 1.5492GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
