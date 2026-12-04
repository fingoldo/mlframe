# `_missingness_fe_twin_gpu` (GPU twin of ``_missingness_fe._bitpack_rows_njit``: the per-row bit-pack of an ``(n, k)`` missingness block into one int64 per row.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `bitpack_rows_backend` (10000000 rows)

Device 107.25 ms per call (call returns after the result copy to the host), host kernel 30.64 ms per call; host / device = 0.29.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.238    0.059    0.238    0.059 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.114    0.029    0.414    0.103 D:\Temp\wt2\src\mlframe\feature_selection\filters\_missingness_fe_twin_gpu.py:48(bitpack_rows_dev)
        4    0.060    0.015    0.060    0.015 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.000    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
       16    0.000    0.000    0.000    0.000 <frozen os>:748(encodekey)
        4    0.000    0.000    0.000    0.000 {built-in method cupy_backends.cuda.api.runtime.memGetInfo}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `cupy_not_equal__bool_int_bool` | 10 | 8.5042ms | 13.7 % |
| `cupy_copy__bool_uint8` | 10 | 8.4507ms | 13.6 % |
| `bitpack_rows` | 10 | 2.2888ms | 3.7 % |
| `[CUDA memcpy DtoH]` | 10 | 23.023ms | 37.0 % |
| `[CUDA memcpy HtoD]` | 10 | 20.030ms | 32.1 % |

Launches per call: 3.0 kernel launches (30 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_not_equal__bool_int_bool` | 0.816147 | 98.48% | 100.00% | 99.32% | 19.659GB/s | 18.008GB/s |
| `bitpack_rows` | 0.845499 | 98.36% | 8.33% | 99.28% | 50.992GB/s | 33.150GB/s |
| `cupy_copy__bool_uint8` | 0.812013 | 97.01% | 100.00% | 98.46% | 19.595GB/s | 18.161GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
