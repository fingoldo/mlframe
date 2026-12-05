# `_discretization_edges_twin_gpu` (GPU twins of the bin-count and bin-edge searches in ``discretization._discretization_edges``: ``_knuth_best_M`` and the Bayesian Blocks core ``_bayesian_blocks_inner``, with the edge assembly ``_bayesian_blocks_bin_edges``.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `bayesian_blocks_inner` (5000 rows)

Device 34.57 ms per call (call returns after the result copy to the host), host kernel 268.28 ms per call; host / device = 7.76.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.137    0.017    0.137    0.017 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.001    0.000 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.139    0.035 D:\Temp\wt2\src\mlframe\feature_selection\filters\_discretization_edges_twin_gpu.py:469(_bb_dp)
        4    0.000    0.000    0.141    0.035 D:\Temp\wt2\src\mlframe\feature_selection\filters\_discretization_edges_twin_gpu.py:332(bayesian_blocks_inner_dev)
       20    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
       20    0.000    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `bayesian_blocks_inner_warp` | 10 | 33.822ms | 100.0 % |
| `[CUDA memcpy HtoD]` | 10 | 8.6650us | 0.0 % |
| `[CUDA memset]` | 50 | 1.1900us | 0.0 % |
| `[CUDA memcpy DtoH]` | 20 | 974ns | 0.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `bayesian_blocks_inner_warp` | 0.249972 | 16.54% | 93.27% | 15.64% | 1.8505GB/s | 17.625MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
