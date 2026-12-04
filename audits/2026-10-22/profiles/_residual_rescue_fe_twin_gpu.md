# `_residual_rescue_fe_twin_gpu` (GPU twins of the least-squares solvers of ``_residual_rescue_fe``: ``_ols_solve`` (normal equations of a design) and ``_solve_normal_equations`` (a Gram system).)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `residual_rescue_gram_backend` (96 rows)

Device 1817.58 ms per call (call returns after the result copy to the host), host kernel 6.47 ms per call; host / device = 0.00.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    7.273    0.909    7.273    0.909 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.001    0.000    0.001    0.000 {built-in method cupy._core.core.array}
        4    0.001    0.000    7.275    1.819 D:\Temp\wt2\src\mlframe\feature_selection\filters\_residual_rescue_fe_twin_gpu.py:134(_solve_from_gram)
       20    0.001    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
       20    0.001    0.000    0.001    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
        4    0.000    0.000    7.277    1.819 D:\Temp\wt2\src\mlframe\feature_selection\filters\_residual_rescue_fe_twin_gpu.py:183(solve_normal_equations_dev)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `jacobi_eig` | 10 | 1.80388s | 100.0 % |
| `coef_from_eig` | 10 | 537.95us | 0.0 % |
| `[CUDA memcpy HtoD]` | 20 | 7.9160us | 0.0 % |
| `[CUDA memset]` | 50 | 964ns | 0.0 % |
| `[CUDA memcpy DtoH]` | 20 | 1.6780us | 0.0 % |

Launches per call: 2.0 kernel launches (20 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `coef_from_eig` | 0.046870 | 16.14% | 25.00% | 52.26% | 882.35MB/s | 15.346MB/s |
| `jacobi_eig` | 0.015625 | 16.60% | 25.00% | 24.99% | 941.45MB/s | 5.1420MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Entry `residual_rescue_ols_backend` (1000000 rows)

Device 116.52 ms per call (call returns after the result copy to the host), host kernel 21.65 ms per call; host / device = 0.19.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.426    0.053    0.426    0.053 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.030    0.004    0.030    0.004 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.460    0.115 D:\Temp\wt2\src\mlframe\feature_selection\filters\_residual_rescue_fe_twin_gpu.py:150(ols_solve_dev)
        4    0.001    0.000    0.427    0.107 D:\Temp\wt2\src\mlframe\feature_selection\filters\_residual_rescue_fe_twin_gpu.py:134(_solve_from_gram)
       28    0.001    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
       28    0.001    0.000    0.001    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `gram_rhs` | 10 | 93.856ms | 88.2 % |
| `jacobi_eig` | 10 | 719.16us | 0.7 % |
| `coef_from_eig` | 10 | 11.584us | 0.0 % |
| `cupy_add__float64_float64_float64` | 20 | 1.5260us | 0.0 % |
| `[CUDA memcpy HtoD]` | 20 | 5.9106ms | 11.1 % |
| `[CUDA memset]` | 70 | 596ns | 0.0 % |
| `[CUDA memcpy DtoH]` | 20 | 835ns | 0.0 % |

Launches per call: 5.0 kernel launches (50 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `gram_rhs` | 0.023435 | 33.25% | 91.67% | 0.49% | 736.78MB/s | 42.903MB/s |
| `coef_from_eig` | 0.015625 | 13.66% | 24.94% | 100.00% | 189.04MB/s | 125.22MB/s |
| `jacobi_eig` | 0.015625 | 16.53% | 25.00% | 25.00% | 220.61KB/s | 463.27KB/s |
| `cupy_add__float64_float64_float64` | 0.023346 | 3.90% | 100.00% | 100.00% | 222.47MB/s | 254.91MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
