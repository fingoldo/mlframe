# `_fe_credit_parsimony_twin_gpu` (GPU twin of ``_fe_credit_parsimony.oof_squared_error``: the per-row out-of-fold squared error of a ridge fit on the intercept and the design.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `oof_squared_error_backend` (500000 rows)

Device 19.40 ms per call (call returns after the result copy to the host), host kernel 19.79 ms per call; host / device = 1.02.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.048    0.012    0.048    0.012 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       20    0.016    0.001    0.016    0.001 {built-in method cupy._core.core.array}
        4    0.002    0.000    0.026    0.006 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_credit_parsimony_twin_gpu.py:137(oof_squared_error_dev)
        4    0.002    0.000    0.018    0.004 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_credit_parsimony_twin_gpu.py:152(block_matrix)
        4    0.000    0.000    0.000    0.000 {method 'sum' of 'cupy._core.core._ndarray_base' objects}
       12    0.000    0.000    0.000    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `parsimony_fold_held_tri_double` | 10 | 5.5212ms | 42.2 % |
| `cupy_copy__float64_float64` | 50 | 174.13us | 6.7 % |
| `parsimony_row_sqerr_double` | 10 | 487.57us | 3.7 % |
| `cupy_fill` | 30 | 70.589us | 1.6 % |
| `void getrf_semiwarp<double, double, int=3, int=1, bool=1>(int, double* const *, int, int*, int*, int)` | 10 | 10.243us | 0.1 % |
| `void trsm_batch_left_upper_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 10 | 7.6990us | 0.1 % |
| `void trsm_batch_left_lower_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 10 | 7.1580us | 0.1 % |
| `cupy_add__float64_float64_float64` | 20 | 2.2540us | 0.0 % |
| `cupy_subtract__float64_float64_float64` | 20 | 1.7310us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 20 | 1.5560us | 0.0 % |
| `cupy_arange__uint_uint_uint64` | 20 | 1.4220us | 0.0 % |
| `void laswp_kernel<double, bool=0>(int, double* const *, int, int, int, int const *, int, int, int)` | 10 | 2.5850us | 0.0 % |
| `cupy_sum` | 10 | 2.5790us | 0.0 % |
| `cupy_tri` | 10 | 1.6700us | 0.0 % |
| `cupy_copy__bool_bool` | 10 | 1.6480us | 0.0 % |
| `cupy_where__bool_float_float64_float64` | 10 | 1.4140us | 0.0 % |
| `[CUDA memcpy HtoD]` | 40 | 1.2197ms | 37.3 % |
| `[CUDA memcpy DtoH]` | 10 | 1.0484ms | 8.0 % |
| `[CUDA memset]` | 20 | 628ns | 0.0 % |

Launches per call: 26.0 kernel launches (260 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_where__bool_float_float64_float64` | 0.031174 | 5.00% | 100.00% | 100.00% | 4.3749GB/s | 268.94MB/s |
| `cupy_fill` | 0.326712 | 34.93% | 0.00% | 50.00% | 2.9579GB/s | 71.149GB/s |
| `cupy_sum` | 0.248596 | 5.94% | 100.00% | 100.00% | 4.7055GB/s | 183.97MB/s |
| `cupy_multiply__float64_float64_float64` | 0.056603 | 18.80% | 100.00% | 100.00% | 5.6810GB/s | 299.84MB/s |
| `parsimony_row_sqerr_double` | 0.956678 | 98.94% | 26.02% | 100.00% | 73.774GB/s | 9.2619GB/s |
| `cupy_subtract__float64_float64_float64` | 0.043713 | 11.82% | 100.00% | 100.00% | 3.0106GB/s | 323.33MB/s |
| `cupy_arange__uint_uint_uint64` | 0.015623 | 5.38% | 0.00% | 62.50% | 8.6199GB/s | 287.88MB/s |
| `void getrf_semiwarp<double, double, int=3, int=1, bool=1>(int, double* const *, int, int*, int*, int)` | 0.062488 | 13.38% | 81.62% | 87.17% | 1.6467GB/s | 139.85MB/s |
| `void trsm_batch_left_upper_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 0.082283 | 12.53% | 65.91% | 72.92% | 2.7295GB/s | 89.104MB/s |
| `void trsm_batch_left_lower_kernel<double>(cublasTrsmBatchParams<double>, double const * const *, double* const *, double const *, double)` | 0.082771 | 12.60% | 65.91% | 72.92% | 3.0711GB/s | 143.27MB/s |
| `cupy_copy__bool_bool` | 0.031203 | 4.70% | 100.00% | 100.00% | 4.0632GB/s | 329.56MB/s |
| `cupy_tri` | 0.031232 | 5.40% | 0.00% | 100.00% | 8.1919GB/s | 215.78MB/s |
| `parsimony_fold_held_tri_double` | 0.670492 | 98.90% | 37.50% | 0.00% | 8.7493GB/s | 267.95MB/s |
| `cupy_add__float64_float64_float64` | 0.058853 | 18.63% | 92.24% | 99.40% | 4.6229GB/s | 322.98MB/s |
| `void laswp_kernel<double, bool=0>(int, double* const *, int, int, int, int const *, int, int, int)` | 0.046282 | 7.03% | 17.05% | 0.00% | 2.0871GB/s | 142.65MB/s |
| `cupy_copy__float64_float64` | 0.387216 | 43.94% | 75.38% | 77.67% | 30.908GB/s | 51.645GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Upper-triangle held-out sums (2026-12-04)

`parsimony_fold_held_tri` sums only the entries with i <= j (the fold Gram is symmetric) and the host-side step mirrors them; the full-entry kernel stays behind `gram="rows_full"`. Whole-call `oof_squared_error_dev`, double, 5 folds, agreement with the full form 1.4e-14:

| Rows x columns | Full entries | Upper triangle |
|---|---|---|
| 200000 x 8 | 9.5 ms | 6.9 ms |
| 200000 x 30 | 47.6 ms | 33.2 ms |
| 1000000 x 8 | 39.4 ms | 31.0 ms |
