# `_fe_usability_signal_twin_gpu` (GPU twin of ``_fe_usability_signal.abs_pearson``: ``|Pearson corr|`` of ``y`` and ``v`` over the jointly finite rows, in one block (or, from ``_MULTI_BLOCK_MIN_ROWS`` rows, a grid-stride launch per pass with the partials combined in block order).)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `abs_pearson_backend` (30000 rows)

Device 0.52 ms per call (call returns after the result copy to the host), host kernel 0.04 ms per call; host / device = 0.08.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.001    0.000    0.001    0.000 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.001    0.000 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.002    0.001 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_usability_signal_twin_gpu.py:161(abs_pearson_dev)
        4    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
       12    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\_internal.py:250(__init__)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `abs_pearson_double` | 10 | 104.00us | 54.3 % |
| `[CUDA memcpy HtoD]` | 20 | 42.297us | 44.2 % |
| `[CUDA memset]` | 10 | 2.1080us | 1.1 % |
| `[CUDA memcpy DtoH]` | 10 | 726ns | 0.4 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `abs_pearson_double` | 0.124383 | 16.12% | 100.00% | 25.00% | 4.4092GB/s | 1.2678GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
