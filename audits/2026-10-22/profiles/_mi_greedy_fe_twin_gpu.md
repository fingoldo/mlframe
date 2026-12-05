# `_mi_greedy_fe_twin_gpu` (GPU twin of the binary transforms of ``_mi_greedy_fe.BINARY_TRANSFORMS``: every binary form of a column pair in one fused launch.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `binary_transform_backend` (10000000 rows)

Device 35.42 ms per call (call returns after the result copy to the host), host kernel 73.09 ms per call; host / device = 2.06.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.090    0.022    0.090    0.022 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       12    0.037    0.003    0.037    0.003 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.039    0.010 D:\Temp\wt2\src\mlframe\feature_selection\filters\_mi_greedy_fe_twin_gpu.py:66(binary_transforms_dev)
        8    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
        4    0.000    0.000    0.039    0.010 D:\Temp\wt2\src\mlframe\feature_selection\filters\_mi_greedy_fe_ktc.py:57(_dev)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `bin_transforms_float` | 10 | 1.5989ms | 6.0 % |
| `[CUDA memcpy HtoD]` | 30 | 4.4911ms | 50.9 % |
| `[CUDA memcpy DtoH]` | 10 | 11.411ms | 43.1 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `bin_transforms_float` | 0.877411 | 99.80% | 90.28% | 100.00% | 57.541GB/s | 27.981GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Kernel `candidate_matrix_float` (2026-12-05, 1000 candidates x 100000 rows, 40 resident source columns)

Makes the greedy CMI candidates (8 unary, 2 trig, 8 binary forms) of a block of specs from the resident source matrix in one launch, so the binner reads them where they are made: the host build (about 0.8 ms per candidate) and the upload of the candidate matrix (400 MB at this size) are gone. 16.0 ms per call (100M values, 25 GB/s of written values). One launch per block.

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `candidate_matrix_float` | 0.877 | 99.11% | 74.06% | 99.54% | 33.8 GB/s | 22.5 GB/s |

Store efficiency is full and the multiprocessors are busy; the load efficiency is the per-thread read of the spec indices (identical across a block, served from cache). Read plus write is 56 GB/s of the 112 GB/s device peak: the transcendental forms (log, tanh, sin, cos) take the rest of the time, so the kernel is not bandwidth-bound and there is no coalescing change to make.
