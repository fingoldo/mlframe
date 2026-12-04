# `_fe_credit_parsimony_twin_gpu` (GPU twin of ``_fe_credit_parsimony.oof_squared_error``: the per-row out-of-fold squared error of a ridge fit on the intercept and the design.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `oof_squared_error_backend` (500000 rows)

Device 17.02 ms per call (call returns after the result copy to the host), host kernel 15.99 ms per call; host / device = 0.94.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.047    0.012    0.047    0.012 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       16    0.013    0.001    0.013    0.001 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.014    0.003 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_credit_parsimony_twin_gpu.py:128(block_matrix)
        4    0.001    0.000    0.019    0.005 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_credit_parsimony_twin_gpu.py:113(oof_squared_error_dev)
        8    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\ranges.py:9(arange)
        4    0.000    0.000    0.000    0.000 {method 'sum' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `parsimony_fold_held_double` | 10 | 5.5209ms | 42.7 % |
| `cupy_copy__float64_float64` | 50 | 169.15us | 6.5 % |
| `parsimony_row_sqerr_double` | 10 | 416.84us | 3.2 % |
| `cupy_fill` | 10 | 200.61us | 1.6 % |
| `void getrf_semiwarp<double, double, int=3, int=1, bool=1>(int, double* const *, int, int*, int*, int)` | 10 | 10.201us | 0.1 % |
| `void trsm_batch_left_upper_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 10 | 7.7020us | 0.1 % |
| `void trsm_batch_left_lower_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 10 | 7.5450us | 0.1 % |
| `cupy_sum` | 10 | 2.9120us | 0.0 % |
| `void laswp_kernel<double, bool=0>(int, double* const *, int, int, int, int const *, int, int, int)` | 10 | 2.8960us | 0.0 % |
| `cupy_arange__uint_uint_uint64` | 20 | 1.3680us | 0.0 % |
| `cupy_add__float64_float64_float64` | 10 | 2.3930us | 0.0 % |
| `cupy_subtract__float64_float64_float64` | 10 | 1.9070us | 0.0 % |
| `[CUDA memcpy HtoD]` | 40 | 1.2343ms | 38.2 % |
| `[CUDA memcpy DtoH]` | 10 | 969.57us | 7.5 % |
| `[CUDA memset]` | 10 | 681ns | 0.0 % |

Launches per call: 17.0 kernel launches (170 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_fill` | 0.932398 | 98.09% | 0.00% | 25.00% | 7.1743MB/s | 74.186GB/s |
| `cupy_sum` | 0.248490 | 5.57% | 100.00% | 100.00% | 1.8403GB/s | 229.09MB/s |
| `parsimony_row_sqerr_double` | 0.957648 | 95.62% | 26.02% | 94.91% | 75.535GB/s | 10.487GB/s |
| `parsimony_fold_held_double` | 0.671480 | 98.98% | 45.31% | 0.00% | 7.1142GB/s | 180.44MB/s |
| `cupy_subtract__float64_float64_float64` | 0.056159 | 19.35% | 100.00% | 100.00% | 2.3741GB/s | 1.0505GB/s |
| `cupy_arange__uint_uint_uint64` | 0.015624 | 5.17% | 0.00% | 62.50% | 924.99MB/s | 511.49MB/s |
| `void getrf_semiwarp<double, double, int=3, int=1, bool=1>(int, double* const *, int, int*, int*, int)` | 0.062487 | 10.84% | 81.62% | 87.17% | 762.50MB/s | 666.36MB/s |
| `void trsm_batch_left_upper_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 0.081170 | 12.19% | 65.91% | 72.92% | 800.67MB/s | 434.34MB/s |
| `void trsm_batch_left_lower_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 0.083405 | 10.50% | 65.91% | 72.92% | 1.1701GB/s | 560.61MB/s |
| `cupy_add__float64_float64_float64` | 0.062176 | 11.63% | 84.48% | 98.79% | 790.81MB/s | 180.76MB/s |
| `void laswp_kernel<double, bool=0>(int, double* const *, int, int, int, int const *, int, int, int)` | 0.044788 | 7.22% | 17.05% | 0.00% | 525.04MB/s | 94.922MB/s |
| `cupy_copy__float64_float64` | 0.390394 | 43.73% | 75.38% | 77.76% | 30.596GB/s | 52.534GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Upper-triangle held-out sums (2026-12-04)

`parsimony_fold_held_tri` sums only the entries with i <= j (the fold Gram is symmetric) and the host-side step mirrors them; the full-entry kernel stays behind `gram="rows_full"`. Whole-call `oof_squared_error_dev`, double, 5 folds, agreement with the full form 1.4e-14:

| Rows x columns | Full entries | Upper triangle |
|---|---|---|
| 200000 x 8 | 9.5 ms | 6.9 ms |
| 200000 x 30 | 47.6 ms | 33.2 ms |
| 1000000 x 8 | 39.4 ms | 31.0 ms |
