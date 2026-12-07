# `_ordinal_pattern_fe_twin_gpu` (GPU twin of ``_ordinal_pattern_fe.ordinal_pattern_ids``: the Bandt-Pompe permutation id of every row of an ``(n, K)`` block, the lexicographic rank of the)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `ordinal_pattern_ids_backend` (10000000 rows)

Device 81.84 ms per call (call returns after the result copy to the host), host kernel 226.17 ms per call; host / device = 2.76.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.193    0.048    0.193    0.048 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.070    0.018    0.070    0.018 {built-in method cupy._core.core.array}
        4    0.051    0.013    0.315    0.079 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ordinal_pattern_fe_twin_gpu.py:97(ordinal_pattern_ids_gpu)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
        4    0.000    0.000    0.315    0.079 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ordinal_pattern_fe_ktc.py:23(_dev)
        4    0.000    0.000    0.000    0.000 {built-in method numpy.empty}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `pattern_ids_float` | 10 | 9.6679ms | 20.0 % |
| `[CUDA memcpy HtoD]` | 10 | 26.332ms | 54.6 % |
| `[CUDA memcpy DtoH]` | 10 | 12.249ms | 25.4 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `pattern_ids_float` | 0.959841 | 97.70% | 24.11% | 91.51% | 17.547GB/s | 48.137GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
