# `_fe_probe_ridge_twin_gpu` (GPU twin of ``_fe_probe_ridge.fit_ridge_closed_form``: the ridge fit of ``y`` on ``X`` with an unpenalised intercept.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `probe_ridge` (2000000 rows)

Device 165.63 ms per call (call returns after the result copy to the host), host kernel 200.77 ms per call; host / device = 1.21.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.523    0.131    0.654    0.163 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_probe_ridge_twin_gpu.py:83(fit_ridge_closed_form_dev)
       16    0.121    0.008    0.121    0.008 {built-in method cupy._core.core.array}
       16    0.003    0.000    0.003    0.000 {method 'sum' of 'cupy._core.core._ndarray_base' objects}
        8    0.002    0.000    0.002    0.000 {method 'mean' of 'cupy._core.core._ndarray_base' objects}
       16    0.001    0.000    0.001    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.001    0.000 {method 'all' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `ridge_centred_gram_split_double` | 20 | 24.410ms | 36.9 % |
| `cupy_sum_with_dtype` | 20 | 8.9410ms | 13.5 % |
| `cupy_mean` | 10 | 17.695ms | 13.4 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 30 | 123.17us | 0.3 % |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 10 | 29.398us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 30 | 3.2250us | 0.0 % |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 10 | 8.8570us | 0.0 % |
| `cupy_prepare_array_indexing` | 40 | 1.7690us | 0.0 % |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 10 | 6.8860us | 0.0 % |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 10 | 6.7170us | 0.0 % |
| `cupy_copy__float64_float64` | 40 | 1.6760us | 0.0 % |
| `cupy_subtract__float64_float64_float64` | 30 | 1.7260us | 0.0 % |
| `cupy_add__float64_float64_float64` | 20 | 1.8950us | 0.0 % |
| `cupy_true_divide__float64_float_float64` | 20 | 1.7660us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 20 | 1.7530us | 0.0 % |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 10 | 3.4650us | 0.0 % |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 10 | 3.0620us | 0.0 % |
| `cupy_scatter_update` | 10 | 3.0520us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 10 | 2.8640us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 20 | 1.3480us | 0.0 % |
| `cupy_arange__int_int_int32` | 20 | 1.2200us | 0.0 % |
| `cupy_take` | 10 | 2.3900us | 0.0 % |
| `cupy_cub_all_pass1` | 10 | 2.1880us | 0.0 % |
| `cupy_cub_all_pass2` | 10 | 2.0790us | 0.0 % |
| `cupy_multiply__float64_float_float64` | 10 | 1.7080us | 0.0 % |
| `cupy_isfinite__float64_bool` | 10 | 1.7020us | 0.0 % |
| `cupy_add__float64_float_float64` | 10 | 1.6860us | 0.0 % |
| `xxtrf4_set_info_ker(int, int*)` | 10 | 1.3370us | 0.0 % |
| `dtrsv_init(int*)` | 10 | 1.2760us | 0.0 % |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 10 | 1.2030us | 0.0 % |
| `copy_info_kernel(int, int*)` | 10 | 1.1390us | 0.0 % |
| `dtrsv_init_up(int*, int)` | 10 | 1.1200us | 0.0 % |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 10 | 1.1030us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 30 | 123.17us | 96.7 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 30 | 3.2250us | 2.5 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 10 | 2.8640us | 0.8 % |
| `[CUDA memcpy HtoD]` | 40 | 11.876ms | 35.9 % |
| `[CUDA memcpy DtoH]` | 50 | 871ns | 0.0 % |
| `[CUDA memset]` | 50 | 650ns | 0.0 % |

Launches per call: 59.0 kernel launches (590 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 0.714500 | 83.19% | 50.54% | 25.00% | 90.579GB/s | 2.2377GB/s |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 0.046004 | 11.20% | 67.86% | 82.50% | 1.0880GB/s | 51.650MB/s |
| `cupy_multiply__float64_float64_float64` | 0.038942 | 8.11% | 95.00% | 100.00% | 8.6609GB/s | 343.55MB/s |
| `cupy_mean` | 0.249993 | 16.53% | 100.00% | 0.05% | 15.511GB/s | 116.16MB/s |
| `cupy_multiply__float_float64_float64` | 0.038617 | 7.24% | 100.00% | 100.00% | 2.9763GB/s | 350.61MB/s |
| `cupy_multiply__float64_float_float64` | 0.015623 | 4.72% | 100.00% | 100.00% | 5.6194GB/s | 317.12MB/s |
| `cupy_take` | 0.015624 | 7.09% | 40.00% | 100.00% | 4.5792GB/s | 263.08MB/s |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 0.015624 | 7.32% | 50.00% | 50.00% | 1.8935GB/s | 240.93MB/s |
| `cupy_arange__int_int_int32` | 0.015625 | 4.46% | 0.00% | 100.00% | 2.9130GB/s | 208.58MB/s |
| `xxtrf4_set_info_ker(int, int*)` | 0.015622 | 3.72% | 0.00% | 12.50% | 2.8742GB/s | 223.27MB/s |
| `cupy_cub_all_pass1` | 0.015622 | 5.95% | 12.50% | 3.13% | 1.4026GB/s | 245.12MB/s |
| `cupy_cub_all_pass2` | 0.015621 | 6.90% | 3.13% | 3.13% | 3.3582GB/s | 229.00MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 0.119531 | 8.31% | 93.75% | 25.00% | 3.4120GB/s | 130.92MB/s |
| `ridge_centred_gram_split_double` | 0.927952 | 96.04% | 77.23% | 0.00% | 13.252GB/s | 553.57MB/s |
| `cupy_subtract__float64_float64_float64` | 0.031131 | 7.35% | 78.04% | 71.30% | 2.9151GB/s | 375.17MB/s |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 0.027082 | 78.11% | 72.04% | 85.00% | 1.3333GB/s | 90.440MB/s |
| `cupy_sum_with_dtype` | 0.249993 | 16.52% | 100.00% | 50.04% | 15.608GB/s | 124.16MB/s |
| `dtrsv_init(int*)` | 0.015617 | 3.02% | 0.00% | 12.50% | 6.2301GB/s | 349.27MB/s |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 0.049881 | 3.88% | 50.00% | 100.00% | 2.3619GB/s | 233.59MB/s |
| `copy_info_kernel(int, int*)` | 0.015606 | 2.81% | 0.00% | 12.50% | 4.2627GB/s | 258.67MB/s |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 0.040976 | 39.98% | 83.33% | 100.00% | 1.8446GB/s | 158.72MB/s |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 0.124844 | 11.56% | 50.00% | 0.00% | 1.9514GB/s | 76.294MB/s |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 0.046218 | 11.41% | 85.00% | 82.50% | 4.4296GB/s | 122.18MB/s |
| `cupy_true_divide__float64_float_float64` | 0.015623 | 5.38% | 62.50% | 62.50% | 2.7153GB/s | 209.00MB/s |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 0.041219 | 17.63% | 0.00% | 0.00% | 2.0311GB/s | 159.99MB/s |
| `cupy_isfinite__float64_bool` | 0.015619 | 5.39% | 50.00% | 50.00% | 4.2089GB/s | 330.12MB/s |
| `cupy_scatter_update` | 0.015623 | 7.84% | 100.00% | 25.00% | 3.3670GB/s | 266.54MB/s |
| `cupy_prepare_array_indexing` | 0.015623 | 7.14% | 100.00% | 100.00% | 4.9235GB/s | 239.93MB/s |
| `cupy_add__float64_float64_float64` | 0.015621 | 5.17% | 100.00% | 100.00% | 3.0642GB/s | 358.01MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 0.117114 | 7.59% | 100.00% | 25.00% | 2.8069GB/s | 142.26MB/s |
| `cupy_add__float64_float_float64` | 0.015621 | 4.97% | 100.00% | 100.00% | 3.1343GB/s | 293.44MB/s |
| `cupy_copy__float64_float64` | 0.027244 | 6.52% | 59.72% | 62.50% | 3.0522GB/s | 419.00MB/s |
| `dtrsv_init_up(int*, int)` | 0.015618 | 2.73% | 0.00% | 12.50% | 8.9664GB/s | 300.51MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Float32 design over the bus (2026-12-04)

HtoD was 35.6% of the device time. `fit_ridge_closed_form_dev(real="auto")` keeps a float32 design in float32 on the device (cupy converted it to float64 on the host first, doubling the bytes) and always carries the target in float64; the kernels widen each value to 64 bits, which is what the host does to the same float32 values, so the fit is unchanged (agreement 1e-6 relative in the test). The Gram buffer of the serial kernel is double precision. Float32 design, 16 columns, whole call:

| Rows | float64 upload | float32 upload |
|---|---|---|
| 200000 | 26.4 ms | 18.5 ms |
| 2000000 | 238.1 ms | 163.1 ms |

A float64 design (the probe classes standardise in float64 on purpose) is unchanged. Credit parsimony keeps its float64 target in the same `[1, design, y]` block, so it has no float32 path; its other re-upload (a new column subset per elimination call) needs a resident design shared by the calls and is left open.
