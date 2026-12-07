# `_cat_target_encoding_and_weighted_twin_gpu` (GPU twin of ``_cat_target_encoding_and_weighted.cell_sum_cnt``: per-cell running sum of y and row count over the rows, by integer atomics on double.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `cell_sum_cnt_backend` (1000000 rows)

Device 4.93 ms per call (call returns after the result copy to the host), host kernel 1.36 ms per call; host / device = 0.28.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.012    0.002    0.012    0.002 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.007    0.001    0.007    0.001 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.021    0.005 D:\Temp\wt2\src\mlframe\feature_selection\filters\_cat_target_encoding_and_weighted_twin_gpu.py:73(cell_sum_cnt_dev)
        8    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\shape_base.py:372(stack)
        8    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `cell_sum_cnt` | 10 | 1.0910ms | 28.5 % |
| `[CUDA memcpy HtoD]` | 20 | 1.3659ms | 71.3 % |
| `[CUDA memset]` | 20 | 2.0410us | 0.1 % |
| `[CUDA memcpy DtoH]` | 20 | 886ns | 0.1 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cell_sum_cnt` | 0.759645 | 99.66% | 100.00% | 0.00% | 16.746GB/s | 352.31MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
