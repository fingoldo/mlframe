# `_row_stat_fe_twin_gpu` (GPU twin of ``_row_stat_fe._standardised_block``: the ``(p, n)`` C-contiguous block of the standardised columns ``(A - mu) / sd``, with every)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `row_stat_standardised_block_backend` (2000000 rows)

Device 60.77 ms per call (call returns after the result copy to the host), host kernel 20.12 ms per call; host / device = 0.33.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.129    0.032    0.129    0.032 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.083    0.021    0.236    0.059 D:\Temp\wt2\src\mlframe\feature_selection\filters\_row_stat_fe_twin_gpu.py:63(standardised_block_gpu)
       12    0.023    0.002    0.023    0.002 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.236    0.059 D:\Temp\wt2\src\mlframe\feature_selection\filters\_row_stat_fe_ktc.py:23(_dev)
        4    0.000    0.000    0.000    0.000 {built-in method cupy_backends.cuda.api.runtime.memGetInfo}
        4    0.000    0.000    0.000    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_device_blocks.py:46(item_blocks)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `std_block_float` | 10 | 5.0802ms | 16.4 % |
| `[CUDA memcpy DtoH]` | 10 | 15.775ms | 51.1 % |
| `[CUDA memcpy HtoD]` | 30 | 3.3415ms | 32.5 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `std_block_float` | 0.828345 | 99.86% | 100.00% | 25.00% | 14.127GB/s | 12.279GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
