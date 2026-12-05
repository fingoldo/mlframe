# `_orthogonal_diff_basis_fe_twin_gpu` (GPU twin of the diff-basis construction of ``_orthogonal_diff_basis_fe``: the pair difference, the affine domain map and every basis cell.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `diff_basis_cells_backend` (4000000 rows)

Device 55.32 ms per call (call returns after the result copy to the host), host kernel 62.77 ms per call; host / device = 1.13.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.141    0.035    0.141    0.035 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.015    0.002    0.015    0.002 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.000    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_diff_basis_fe_twin_gpu.py:115(_launch)
        4    0.000    0.000    0.016    0.004 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_diff_basis_fe_twin_gpu.py:190(diff_basis_cells_dev)
        4    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `diff_basis_cells_double` | 10 | 2.6199ms | 6.4 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, float*, unsigned int, cuda::std::__4::plus<void>, float, float, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, unsigned int)` | 1 | 3.4570us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, float*, unsigned int, cuda::std::__4::plus<void>, float, float, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, unsigned int)` | 1 | 3.4570us | 100.0 % |
| `[CUDA memcpy DtoH]` | 11 | 30.340ms | 81.2 % |
| `[CUDA memcpy HtoD]` | 21 | 2.4318ms | 12.4 % |

Launches per call: 1.2 kernel launches (12 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `diff_basis_cells_double` | 0.837734 | 99.87% | 90.28% | 100.00% | 40.830GB/s | 38.815GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, float*, unsigned int, cuda::std::__4::plus<void>, float, float, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, unsigned int)` | 0.123513 | 8.11% | 12.50% | 12.50% | 5.1848GB/s | 227.74MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Entry `diff_basis_nonpoly_backend` (4000000 rows)

Device 79.47 ms per call (call returns after the result copy to the host), host kernel 193.70 ms per call; host / device = 2.44.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.270    0.068    0.270    0.068 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       16    0.014    0.001    0.014    0.001 {built-in method cupy._core.core.array}
        4    0.003    0.001    0.011    0.003 D:\Temp\wt2\src\mlframe\feature_selection\filters\hermite_fe\_nonpoly_cells_gpu.py:165(nonpoly_block_gpu)
        8    0.002    0.000    0.002    0.000 {built-in method cupy._core._routines_manipulation.concatenate_method}
        4    0.001    0.000    0.001    0.000 {method 'min' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.295    0.074 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ktc_entry.py:47(_sweep_device)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `nonpoly_cells` | 10 | 16.259ms | 17.2 % |
| `cupy_cub_max` | 10 | 10.275ms | 10.8 % |
| `cupy_cub_min` | 10 | 9.6982ms | 10.2 % |
| `fourier_eval_double` | 9 | 5.5369ms | 5.3 % |
| `cupy_copy__float64_float64` | 60 | 1.3290us | 0.0 % |
| `cupy_absolute__float64_float64` | 20 | 1.4330us | 0.0 % |
| `cupy_subtract__float64_float64_float64` | 10 | 1.9640us | 0.0 % |
| `cupy_less_equal__float64_float64_bool` | 10 | 1.7270us | 0.0 % |
| `cupy_add__float64_float64_float64` | 10 | 1.7240us | 0.0 % |
| `cupy_copy__bool_bool` | 10 | 1.6890us | 0.0 % |
| `cupy_where__bool_float_float64_float64` | 10 | 1.6730us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 10 | 1.6670us | 0.0 % |
| `cupy_add__float64_float_float64` | 10 | 1.5360us | 0.0 % |
| `cupy_copy__int_int32` | 10 | 1.4170us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, float*, unsigned int, cuda::std::__4::plus<void>, float, float, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, unsigned int)` | 1 | 2.9440us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, float*, unsigned int, cuda::std::__4::plus<void>, float, float, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, unsigned int)` | 1 | 2.9440us | 100.0 % |
| `[CUDA memcpy DtoH]` | 20 | 21.777ms | 46.0 % |
| `[CUDA memcpy HtoD]` | 49 | 2.0345ms | 10.5 % |
| `[CUDA memset]` | 20 | 619ns | 0.0 % |

Launches per call: 20.1 kernel launches (201 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_where__bool_float_float64_float64` | 0.015623 | 5.82% | 14.06% | 25.00% | 4.9885GB/s | 413.92MB/s |
| `cupy_copy__int_int32` | 0.015622 | 4.73% | 0.00% | 37.50% | 4.6406GB/s | 190.28MB/s |
| `fourier_eval_double` | 0.683940 | 98.66% | 63.39% | 95.02% | 7.0972GB/s | 5.5181GB/s |
| `cupy_multiply__float_float64_float64` | 0.015621 | 5.54% | 25.00% | 25.00% | 2.8482GB/s | 305.22MB/s |
| `cupy_cub_max` | 0.249999 | 16.50% | 25.00% | 0.00% | 4.5693GB/s | 136.15MB/s |
| `cupy_subtract__float64_float64_float64` | 0.015622 | 5.17% | 25.00% | 25.00% | 5.9650GB/s | 614.07MB/s |
| `cupy_less_equal__float64_float64_bool` | 0.015621 | 5.33% | 25.00% | 3.13% | 5.5538GB/s | 322.42MB/s |
| `cupy_copy__bool_bool` | 0.015623 | 4.83% | 3.13% | 3.13% | 3.2089GB/s | 302.15MB/s |
| `nonpoly_cells` | 0.830695 | 97.10% | 55.78% | 92.49% | 4.0548GB/s | 6.4142GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, float*, unsigned int, cuda::std::__4::plus<void>, float, float, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<float, unsigned int, cuda::std::__4::plus<void>>::Policy600, float*, unsigned int)` | 0.123538 | 3.19% | 12.50% | 12.50% | 15.296GB/s | 581.90MB/s |
| `cupy_add__float64_float64_float64` | 0.015623 | 5.12% | 25.00% | 25.00% | 4.0370GB/s | 531.12MB/s |
| `cupy_add__float64_float_float64` | 0.015623 | 4.89% | 25.00% | 25.00% | 3.7165GB/s | 614.69MB/s |
| `cupy_absolute__float64_float64` | 0.015622 | 5.27% | 25.00% | 25.00% | 6.0920GB/s | 396.15MB/s |
| `cupy_copy__float64_float64` | 0.015621 | 4.75% | 50.00% | 50.00% | 6.3365GB/s | 449.97MB/s |
| `cupy_cub_min` | 0.249998 | 16.44% | 25.00% | 0.00% | 4.5087GB/s | 178.91MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Entry `diff_basis_pair_diff_backend` (4000000 rows)

Device 37.95 ms per call (call returns after the result copy to the host), host kernel 21.61 ms per call; host / device = 0.57.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.039    0.010    0.089    0.022 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_diff_basis_fe_twin_gpu.py:127(pair_diff_dev)
        4    0.037    0.009    0.037    0.009 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.029    0.004    0.029    0.004 {built-in method cupy._core.core.array}
        8    0.016    0.002    0.019    0.002 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_diff_basis_fe_twin_gpu.py:121(_finite_mean)
       16    0.002    0.000    0.002    0.000 {method 'sum' of 'cupy._core.core._ndarray_base' objects}
       12    0.002    0.000    0.002    0.000 {method 'all' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `cupy_isfinite__float64_bool` | 50 | 388.61us | 7.3 % |
| `cupy_where__bool_float64_float_float64` | 20 | 719.77us | 5.5 % |
| `pair_diff_double` | 10 | 1.0760ms | 4.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 20 | 327.88us | 2.5 % |
| `cupy_copy__bool_bool` | 20 | 299.23us | 2.3 % |
| `cupy_cub_all_pass1` | 30 | 194.57us | 2.2 % |
| `cupy_cub_sum_pass1` | 20 | 126.27us | 1.0 % |
| `cupy_cub_all_pass2` | 30 | 2.1600us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 20 | 2.9420us | 0.0 % |
| `cupy_cub_sum_pass2` | 20 | 2.4680us | 0.0 % |
| `cupy_true_divide__float64_float_float64` | 20 | 1.6200us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 20 | 327.88us | 99.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 20 | 2.9420us | 0.9 % |
| `[CUDA memcpy HtoD]` | 20 | 5.4503ms | 41.3 % |
| `[CUDA memcpy DtoH]` | 80 | 1.1190ms | 33.9 % |

Launches per call: 30.0 kernel launches (300 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_where__bool_float64_float_float64` | 0.927389 | 99.55% | 100.00% | 100.00% | 48.938GB/s | 41.747GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 0.975944 | 98.10% | 50.00% | 25.00% | 93.357GB/s | 1.2445GB/s |
| `cupy_cub_all_pass1` | 0.901769 | 97.15% | 25.00% | 3.13% | 33.881GB/s | 3.4018GB/s |
| `cupy_cub_all_pass2` | 0.238385 | 7.03% | 24.82% | 3.13% | 3.8979GB/s | 709.98MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 0.121251 | 8.61% | 100.00% | 25.00% | 5.9900GB/s | 450.85MB/s |
| `cupy_copy__bool_bool` | 0.812304 | 98.63% | 100.00% | 100.00% | 20.665GB/s | 19.131GB/s |
| `pair_diff_double` | 0.910777 | 99.68% | 100.00% | 100.00% | 61.982GB/s | 30.014GB/s |
| `cupy_isfinite__float64_bool` | 0.868355 | 99.16% | 50.00% | 100.00% | 80.893GB/s | 10.697GB/s |
| `cupy_true_divide__float64_float_float64` | 0.015624 | 5.78% | 25.00% | 25.00% | 3.4824GB/s | 166.72MB/s |
| `cupy_cub_sum_pass1` | 0.894583 | 97.54% | 25.00% | 12.50% | 36.323GB/s | 3.8333GB/s |
| `cupy_cub_sum_pass2` | 0.246156 | 7.08% | 24.97% | 12.50% | 6.5555GB/s | 0.9963GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
