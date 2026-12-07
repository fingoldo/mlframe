# `_random_fourier_features_fe_twin_gpu` (GPU twin of ``_random_fourier_features_fe._apply_rff_params``: the closed-form random Fourier expansion ``sqrt(2/m) * cos((X @ W) / bandwidth + b)``)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `random_fourier_apply_backend` (1000000 rows)

Device 219.14 ms per call (call returns after the result copy to the host), host kernel 377.30 ms per call; host / device = 1.72.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.489    0.061    0.489    0.061 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.297    0.074    0.795    0.199 D:\Temp\wt2\src\mlframe\feature_selection\filters\_random_fourier_features_fe_twin_gpu.py:69(apply_rff_params_gpu)
       16    0.008    0.000    0.008    0.001 {built-in method cupy._core.core.array}
        8    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
       24    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\_internal.py:250(__init__)
        4    0.000    0.000    0.000    0.000 {built-in method numpy.empty}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `rff_apply_float` | 20 | 23.342ms | 39.3 % |
| `[CUDA memcpy DtoH]` | 20 | 34.736ms | 58.5 % |
| `[CUDA memcpy HtoD]` | 40 | 632.40us | 2.1 % |

Launches per call: 2.0 kernel launches (20 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `rff_apply_float` | 0.898023 | 99.76% | 87.00% | 99.93% | 2.1748GB/s | 5.0149GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
