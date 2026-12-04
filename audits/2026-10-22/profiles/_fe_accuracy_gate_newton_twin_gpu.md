# `_fe_accuracy_gate_newton_twin_gpu` (GPU twin of ``_fe_accuracy_gate_newton.fit_logistic_ridge_newton_numpy``: the binary L2 logistic fit by damped Newton, on the device.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `newton` (1000000 rows)

Device 428.18 ms per call (call returns after the result copy to the host), host kernel 1329.04 ms per call; host / device = 3.10.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       36    1.648    0.046    1.649    0.046 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.051    0.006    0.051    0.006 {built-in method cupy._core.core.array}
       28    0.006    0.000    0.009    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_accuracy_gate_newton_twin_gpu.py:284(_newton_iteration)
       36    0.003    0.000    0.004    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_accuracy_gate_newton_twin_gpu.py:294(_trial_chunk)
        4    0.001    0.000    1.661    0.415 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_accuracy_gate_newton_twin_gpu.py:247(_fit_device)
       92    0.001    0.000    0.001    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_accuracy_gate_newton_twin_gpu.py:301(np_int64)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `newton_stats_double` | 70 | 35.376ms | 59.9 % |
| `nw_trials_double` | 90 | 14.731ms | 32.1 % |
| `cupy_copy__float64_float64` | 30 | 3.4535ms | 2.5 % |
| `nw_solve` | 70 | 97.065us | 0.2 % |
| `cupy_fill` | 10 | 78.787us | 0.0 % |
| `nw_select` | 90 | 8.4940us | 0.0 % |
| `nw_zero` | 70 | 1.2310us | 0.0 % |
| `[CUDA memcpy HtoD]` | 20 | 11.075ms | 5.4 % |
| `[CUDA memcpy DtoH]` | 90 | 1.0270us | 0.0 % |
| `[CUDA memset]` | 30 | 1.0860us | 0.0 % |

Launches per call: 43.0 kernel launches (430 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_fill` | 0.833981 | 95.97% | 0.00% | 100.00% | 20.665MB/s | 92.690GB/s |
| `nw_solve` | 0.015625 | 16.21% | 26.08% | 26.27% | 212.93MB/s | 79.119MB/s |
| `nw_zero` | 0.122451 | 7.42% | 0.00% | 99.38% | 790.78MB/s | 804.36MB/s |
| `nw_select` | 0.015625 | 12.85% | 25.00% | 25.00% | 776.70MB/s | 155.64MB/s |
| `cupy_copy__float64_float64` | 0.874254 | 99.09% | 75.00% | 71.16% | 61.243GB/s | 27.517GB/s |
| `newton_stats_double` | 0.972597 | 98.99% | 99.16% | 0.00% | 22.148GB/s | 303.12MB/s |
| `nw_trials_double` | 0.186518 | 98.70% | 85.67% | 0.00% | 9.2966GB/s | 206.24MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Parallel host Hessian (2026-12-04)

`_gradient_and_hessian_par` forms the gradient and the lower triangle of the Hessian by `4 * threads` row chunks under `prange`; `_newton_kernel(..., nchunk)` selects it. The host dispatch is now by column count: the BLAS form from `_BLAS_MIN_COLUMNS = 200`, the parallel kernel below it once `n p^2 >= 5e5`, the serial kernel under that. Host Newton fit, milliseconds, 8 numba threads on a 4-core host (maximum weight difference to the serial kernel 9e-16):

| Rows x columns | Serial | Parallel | BLAS |
|---|---|---|---|
| 20000 x 20 | 21.0 | 10.4 | 29.7 |
| 20000 x 50 | 89.6 | 31.3 | 79.1 |
| 100000 x 30 | 208.7 | 79.4 | 208.1 |
| 30000 x 100 | 343.9 | 133.4 | 254.3 |
| 200000 x 60 | 1144.2 | 378.7 | 987.9 |
| 100000 x 150 | 2645.1 | 1051.0 | 1378.0 |
| 30000 x 200 | 1343.3 | 673.0 | 543.2 |
| 20000 x 400 | 5522.9 | 3742.5 | 1067.3 |

The old rule (BLAS from `n p^2 = 1e8`) chose the slower BLAS form on every row of the table below 200 columns.
