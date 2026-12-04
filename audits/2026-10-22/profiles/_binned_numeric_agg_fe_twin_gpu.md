# `_binned_numeric_agg_fe_twin_gpu` (GPU twin of ``_binned_numeric_agg_fe.centered_moments``: two-pass mean and centred sums of squares, cubes and fourth powers over one column, one fused block (or, from ``_MULTI_BLOCK_MIN_ROWS`` rows, a grid-stride launch per pass with the partials summed in block order).)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `centered_moments_backend` (1000000 rows)

Device 2.91 ms per call (call returns after the result copy to the host), host kernel 3.67 ms per call; host / device = 1.26.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.006    0.001    0.006    0.001 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.005    0.001    0.005    0.001 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.008    0.002 D:\Temp\wt2\src\mlframe\feature_selection\filters\_binned_numeric_agg_fe_twin_gpu.py:142(_centered_moments_blocks)
        8    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
        8    0.000    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
        8    0.000    0.000    0.000    0.000 {method 'reduce' of 'numpy.ufunc' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `centered_moments_blocks` | 10 | 179.60us | 11.2 % |
| `centered_sum_blocks` | 10 | 87.673us | 5.5 % |
| `[CUDA memcpy HtoD]` | 10 | 1.3254ms | 83.0 % |
| `[CUDA memcpy DtoH]` | 20 | 1.2320us | 0.1 % |
| `[CUDA memset]` | 20 | 857ns | 0.1 % |

Launches per call: 2.0 kernel launches (20 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `centered_sum_blocks` | 0.962241 | 96.15% | 100.00% | 25.00% | 83.830GB/s | 4.4989GB/s |
| `centered_moments_blocks` | 0.972379 | 97.40% | 100.00% | 25.00% | 43.509GB/s | 1.7299GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
