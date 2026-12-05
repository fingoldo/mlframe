# `_batch_pair_mi_cuda_shared_fused_twin_gpu` (GPU twin of ``_batch_pair_mi_cuda_shared_fused.col_min_max``: per-column minimum and maximum of an integer code matrix; one block per column strides the rows.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `column_code_bounds_backend` (4000000 rows)

Device 699.11 ms per call (call returns after the result copy to the host), host kernel 17.94 ms per call; host / device = 0.03.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       16    2.338    0.146    2.338    0.146 {built-in method cupy._core.core.array}
       32    0.354    0.011    0.354    0.011 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.003    0.001    2.698    0.674 D:\Temp\wt2\src\mlframe\feature_selection\filters\_batch_pair_mi_cuda_shared_fused_twin_gpu.py:109(col_min_max_dev)
       32    0.001    0.000    0.001    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
       32    0.001    0.000    0.002    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
       48    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\_internal.py:250(__init__)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `col_min_max` | 40 | 5.7322ms | 11.9 % |
| `[CUDA memcpy HtoD]` | 40 | 42.303ms | 88.1 % |
| `[CUDA memcpy DtoH]` | 80 | 1.2360us | 0.0 % |
| `[CUDA memset]` | 80 | 650ns | 0.0 % |

Launches per call: 4.0 kernel launches (40 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `col_min_max` | 0.166870 | 98.24% | 25.00% | 7.83% | 58.882GB/s | 220.05MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
