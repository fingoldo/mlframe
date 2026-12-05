# `_pairs_setup_corr_twin_gpu` (GPU twin of the pair correlations in ``_feature_engineering_pairs._pairs_setup``: the absolute Pearson of the rank-1 product ``wa * wb`` with the target, and of each factor.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `pair_synergy_corr_backend` (1000000 rows)

Device 82.20 ms per call (call returns after the result copy to the host), host kernel 234.36 ms per call; host / device = 2.85.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.194    0.048    0.194    0.049 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       20    0.125    0.006    0.126    0.006 {built-in method cupy._core.core.array}
        8    0.002    0.000    0.002    0.000 {built-in method cupy._core.core.ascontiguousarray}
        4    0.001    0.000    0.203    0.051 D:\Temp\wt2\src\mlframe\feature_selection\filters\_pairs_setup_corr_twin_gpu.py:120(pair_synergy_corr_dev)
        4    0.001    0.000    0.324    0.081 D:\Temp\wt2\src\mlframe\feature_selection\filters\_pairs_setup_corr_ktc.py:76(_dev)
       16    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\_internal.py:250(__init__)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `cupy_copy__float64_float64` | 20 | 7.1492ms | 21.2 % |
| `pair_synergy_corr_double` | 10 | 8.6195ms | 12.8 % |
| `[CUDA memcpy HtoD]` | 30 | 14.842ms | 66.0 % |
| `[CUDA memcpy DtoH]` | 10 | 1.3340us | 0.0 % |

Launches per call: 3.0 kernel launches (30 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `pair_synergy_corr_double` | 0.168701 | 93.77% | 100.00% | 0.08% | 60.838GB/s | 184.58MB/s |
| `cupy_copy__float64_float64` | 0.812008 | 98.85% | 25.00% | 99.45% | 70.099GB/s | 17.321GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
