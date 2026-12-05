# `_orthogonal_cluster_basis_fe_twin_gpu` (GPU twin of the replay branch of ``_orthogonal_cluster_basis_fe.compute_cluster_aggregate`` for the linear aggregators.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `cluster_linear_aggregate_backend` (10000000 rows)

Device 505.74 ms per call (call returns after the result copy to the host), host kernel 57.68 ms per call; host / device = 0.11.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       88    1.660    0.019    1.661    0.019 {built-in method cupy._core.core.array}
        4    0.166    0.041    0.166    0.041 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       12    0.004    0.000    0.004    0.000 {built-in method cupy._core._routines_manipulation.concatenate_method}
        4    0.002    0.001    1.673    0.418 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_cluster_basis_fe_twin_gpu.py:54(cluster_linear_aggregate_dev)
       88    0.002    0.000    0.002    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
       12    0.001    0.000    1.660    0.138 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_cluster_basis_fe_twin_gpu.py:83(<listcomp>)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `cupy_copy__float64_float64` | 190 | 1.6689ms | 20.1 % |
| `cluster_linear_aggregate_double` | 30 | 6.8981ms | 13.1 % |
| `cupy_greater__float64_float_bool` | 10 | 2.5920us | 0.0 % |
| `cupy_where__bool_float64_float_float64` | 10 | 1.6700us | 0.0 % |
| `cupy_copy__bool_bool` | 10 | 1.4620us | 0.0 % |
| `[CUDA memcpy HtoD]` | 220 | 3.6147ms | 50.4 % |
| `[CUDA memcpy DtoH]` | 10 | 25.842ms | 16.4 % |

Launches per call: 25.0 kernel launches (250 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_where__bool_float64_float_float64` | 0.015619 | 5.38% | 56.25% | 75.00% | 4.2116GB/s | 488.58MB/s |
| `cupy_greater__float64_float_bool` | 0.015622 | 5.29% | 75.00% | 18.75% | 7.4966GB/s | 320.25MB/s |
| `cupy_copy__bool_bool` | 0.015620 | 4.62% | 18.75% | 18.75% | 3.9205GB/s | 341.67MB/s |
| `cluster_linear_aggregate_double` | 0.610921 | 98.46% | 25.00% | 92.08% | 22.774GB/s | 3.9126GB/s |
| `cupy_copy__float64_float64` | 0.862287 | 93.37% | 98.68% | 27.60% | 17.113GB/s | 61.330GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
