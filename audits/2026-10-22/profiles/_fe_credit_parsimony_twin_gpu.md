# `_fe_credit_parsimony_twin_gpu` (GPU twin of ``_fe_credit_parsimony.oof_squared_error``: the per-row out-of-fold squared error of a ridge fit on the intercept and the design.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `oof_squared_error_backend` (500000 rows)

Device 127.72 ms per call (call returns after the result copy to the host), host kernel 144.45 ms per call; host / device = 1.13.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.487    0.122    0.487    0.122 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       16    0.020    0.001    0.020    0.001 {built-in method cupy._core.core.array}
        4    0.003    0.001    0.026    0.007 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_credit_parsimony_twin_gpu.py:75(oof_squared_error_dev)
       16    0.001    0.000    0.001    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
        8    0.001    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\ranges.py:9(arange)
        4    0.000    0.000    0.002    0.001 D:\ProgramData\anaconda3\Lib\site-packages\cupy\cublas.py:25(batched_gesv)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `parsimony_fold_gram_double` | 10 | 109.55ms | 93.6 % |
| `cupy_copy__float64_float64` | 70 | 125.59us | 0.8 % |
| `parsimony_row_sqerr_double` | 10 | 423.58us | 0.4 % |
| `cupy_fill` | 10 | 208.90us | 0.2 % |
| `void getrf_semiwarp<double, double, int=3, int=1, bool=1>(int, double* const *, int, int*, int*, int)` | 10 | 10.403us | 0.0 % |
| `void trsm_batch_left_upper_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 10 | 7.8040us | 0.0 % |
| `void trsm_batch_left_lower_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 10 | 7.6250us | 0.0 % |
| `void laswp_kernel<double, bool=0>(int, double* const *, int, int, int, int const *, int, int, int)` | 10 | 2.9500us | 0.0 % |
| `cupy_arange__uint_uint_uint64` | 20 | 1.3720us | 0.0 % |
| `cupy_add__float64_float64_float64` | 10 | 2.0160us | 0.0 % |
| `[CUDA memcpy HtoD]` | 40 | 1.2306ms | 4.2 % |
| `[CUDA memcpy DtoH]` | 10 | 1.0206ms | 0.9 % |

Launches per call: 17.0 kernel launches (170 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_fill` | 0.932283 | 97.70% | 0.00% | 25.00% | 1.3754GB/s | 70.345GB/s |
| `parsimony_row_sqerr_double` | 0.959410 | 92.06% | 26.02% | 88.03% | 74.595GB/s | 11.455GB/s |
| `cupy_arange__uint_uint_uint64` | 0.015623 | 5.93% | 0.00% | 62.50% | 5.5116GB/s | 433.16MB/s |
| `void getrf_semiwarp<double, double, int=3, int=1, bool=1>(int, double* const *, int, int*, int*, int)` | 0.062487 | 12.42% | 81.62% | 87.17% | 2.8023GB/s | 130.40MB/s |
| `void trsm_batch_left_upper_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 0.083022 | 12.69% | 65.91% | 72.92% | 5.7899GB/s | 224.65MB/s |
| `void trsm_batch_left_lower_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 0.082197 | 10.75% | 65.91% | 72.92% | 8.1179GB/s | 1.0804GB/s |
| `cupy_add__float64_float64_float64` | 0.062232 | 13.91% | 92.80% | 98.79% | 6.5294GB/s | 24.551GB/s |
| `void laswp_kernel<double, bool=0>(int, double* const *, int, int, int, int const *, int, int, int)` | 0.048172 | 7.83% | 17.05% | 0.00% | 3.5096GB/s | 137.67MB/s |
| `parsimony_fold_gram_double` | 0.052086 | 49.57% | 74.26% | 0.17% | 1.9440GB/s | 60.230MB/s |
| `cupy_copy__float64_float64` | 0.289663 | 34.47% | 79.40% | 83.50% | 32.119GB/s | 50.846GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
