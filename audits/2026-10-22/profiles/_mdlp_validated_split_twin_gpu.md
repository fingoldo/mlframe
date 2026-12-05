# `_mdlp_validated_split_twin_gpu` (GPU twin of ``_mdlp_validated_split._permutation_null_gain_njit``: the null gain of the MDLP best split under ``n_permutations`` label shuffles.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `permutation_null_gain` (20000 rows)

Device 15.37 ms per call (call returns after the result copy to the host), host kernel 15.23 ms per call; host / device = 0.99.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.058    0.015    0.058    0.015 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.002    0.001    0.064    0.016 D:\Temp\wt2\src\mlframe\feature_selection\filters\_mdlp_validated_split_twin_gpu.py:383(permutation_null_gain_dev)
        8    0.001    0.000    0.002    0.000 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\ranges.py:9(arange)
        8    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
        4    0.000    0.000    0.064    0.016 D:\Temp/scratchpad\prof_cases.py:24(<lambda>)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `fy_shuffle` | 10 | 10.574ms | 73.3 % |
| `perm_null_gain_scan` | 10 | 3.4028ms | 23.6 % |
| `cupy_copy__uint8_uint8` | 10 | 376.94us | 2.6 % |
| `cupy_log__float64_float64` | 10 | 16.444us | 0.1 % |
| `cupy_maximum__float64_float_float64` | 10 | 3.3440us | 0.0 % |
| `cupy_arange__float_float_float64` | 10 | 3.0910us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 10 | 2.8800us | 0.0 % |
| `[CUDA memcpy HtoD]` | 20 | 17.156us | 0.2 % |
| `[CUDA memcpy DtoH]` | 10 | 1.1420us | 0.0 % |
| `[CUDA memset]` | 10 | 652ns | 0.0 % |

Launches per call: 7.0 kernel launches (70 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_copy__uint8_uint8` | 0.807129 | 98.12% | 100.00% | 100.00% | 1.9042GB/s | 12.297GB/s |
| `cupy_multiply__float64_float64_float64` | 0.817646 | 55.13% | 99.99% | 99.99% | 115.19GB/s | 43.892GB/s |
| `fy_shuffle` | 0.017584 | 98.37% | 3.13% | 3.12% | 9.6312GB/s | 9.2152GB/s |
| `cupy_log__float64_float64` | 0.838948 | 75.40% | 99.99% | 99.99% | 7.6263GB/s | 5.2797GB/s |
| `cupy_maximum__float64_float_float64` | 0.737344 | 53.55% | 99.99% | 99.99% | 45.554GB/s | 28.941GB/s |
| `cupy_arange__float_float_float64` | 0.791792 | 35.27% | 0.00% | 99.99% | 3.2985GB/s | 36.303GB/s |
| `perm_null_gain_scan` | 0.539776 | 92.62% | 18.01% | 6.32% | 16.854GB/s | 804.89MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
