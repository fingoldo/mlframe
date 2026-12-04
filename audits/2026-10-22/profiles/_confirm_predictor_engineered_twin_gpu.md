# `_confirm_predictor_engineered_twin_gpu` (GPU twin of ``_confirm_predictor_engineered._occupied_cells_over``: the number of distinct ``(base class, variables...)`` tuples among the rows.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `occupied_cells_backend` (1000000 rows)

Device 21.98 ms per call (call returns after the result copy to the host), host kernel 8.73 ms per call; host / device = 0.40.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.045    0.011    0.072    0.018 D:\Temp\wt2\src\mlframe\feature_selection\filters\_confirm_predictor_engineered_twin_gpu.py:67(occupied_cells_dev)
       12    0.021    0.002    0.021    0.002 {built-in method cupy._core.core.array}
        8    0.005    0.001    0.005    0.001 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\ranges.py:9(arange)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
       12    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `occ_mark` | 10 | 316.69us | 8.7 % |
| `cupy_arange__int_int_int64` | 10 | 4.2780us | 0.1 % |
| `occ_popcount` | 10 | 3.0240us | 0.1 % |
| `[CUDA memcpy HtoD]` | 30 | 1.1093ms | 91.0 % |
| `[CUDA memset]` | 30 | 748ns | 0.1 % |
| `[CUDA memcpy DtoH]` | 20 | 827ns | 0.1 % |

Launches per call: 3.0 kernel launches (30 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `occ_popcount` | 0.171234 | 29.81% | 100.00% | 0.00% | 8.9695GB/s | 2.2137GB/s |
| `cupy_arange__int_int_int64` | 0.015623 | 5.64% | 0.00% | 75.00% | 5.2083GB/s | 497.57MB/s |
| `occ_mark` | 0.925034 | 99.14% | 82.69% | 0.00% | 63.126GB/s | 1.3044GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
