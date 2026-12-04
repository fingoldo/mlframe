# `_fe_probe_ridge_twin_gpu` (GPU twin of ``_fe_probe_ridge.fit_ridge_closed_form``: the ridge fit of ``y`` on ``X`` with an unpenalised intercept.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `probe_ridge` (2000000 rows)

Device 148.81 ms per call (call returns after the result copy to the host), host kernel 195.75 ms per call; host / device = 1.32.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.489    0.122    0.597    0.149 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_probe_ridge_twin_gpu.py:83(fit_ridge_closed_form_dev)
       16    0.099    0.006    0.099    0.006 {built-in method cupy._core.core.array}
       16    0.002    0.000    0.002    0.000 {method 'sum' of 'cupy._core.core._ndarray_base' objects}
        8    0.001    0.000    0.001    0.000 {method 'mean' of 'cupy._core.core._ndarray_base' objects}
       16    0.001    0.000    0.001    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.001    0.000 {method 'all' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `ridge_centred_gram_split_double` | 20 | 22.738ms | 36.8 % |
| `cupy_sum_with_dtype` | 20 | 8.4679ms | 13.7 % |
| `cupy_mean` | 10 | 16.705ms | 13.5 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 30 | 107.16us | 0.3 % |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 10 | 29.241us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 30 | 3.1700us | 0.0 % |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 10 | 8.8000us | 0.0 % |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 10 | 6.6360us | 0.0 % |
| `cupy_prepare_array_indexing` | 40 | 1.6250us | 0.0 % |
| `cupy_copy__float64_float64` | 40 | 1.5740us | 0.0 % |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 10 | 5.5640us | 0.0 % |
| `cupy_subtract__float64_float64_float64` | 30 | 1.6990us | 0.0 % |
| `cupy_scatter_update` | 10 | 3.9480us | 0.0 % |
| `cupy_add__float64_float64_float64` | 20 | 1.9050us | 0.0 % |
| `cupy_isfinite__float64_bool` | 10 | 3.6760us | 0.0 % |
| `cupy_true_divide__float64_float_float64` | 20 | 1.7400us | 0.0 % |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 10 | 3.4110us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 20 | 1.6940us | 0.0 % |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 10 | 3.0300us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 10 | 2.8510us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 20 | 1.3180us | 0.0 % |
| `cupy_arange__int_int_int32` | 20 | 1.2080us | 0.0 % |
| `cupy_take` | 10 | 2.3640us | 0.0 % |
| `cupy_cub_all_pass1` | 10 | 2.2110us | 0.0 % |
| `cupy_cub_all_pass2` | 10 | 2.0890us | 0.0 % |
| `cupy_add__float64_float_float64` | 10 | 1.6670us | 0.0 % |
| `cupy_multiply__float64_float_float64` | 10 | 1.6090us | 0.0 % |
| `dtrsv_init(int*)` | 10 | 1.3370us | 0.0 % |
| `xxtrf4_set_info_ker(int, int*)` | 10 | 1.3280us | 0.0 % |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 10 | 1.1960us | 0.0 % |
| `dtrsv_init_up(int*, int)` | 10 | 1.1710us | 0.0 % |
| `copy_info_kernel(int, int*)` | 10 | 1.1230us | 0.0 % |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 10 | 1.1040us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 30 | 107.16us | 96.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 30 | 3.1700us | 2.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 10 | 2.8510us | 0.8 % |
| `[CUDA memcpy HtoD]` | 40 | 11.010ms | 35.6 % |
| `[CUDA memset]` | 50 | 780ns | 0.0 % |
| `[CUDA memcpy DtoH]` | 50 | 775ns | 0.0 % |

Launches per call: 59.0 kernel launches (590 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 0.713539 | 80.20% | 50.54% | 25.00% | 90.753GB/s | 2.6080GB/s |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 0.047208 | 11.27% | 67.86% | 82.50% | 1.0553GB/s | 76.357MB/s |
| `cupy_multiply__float64_float64_float64` | 0.038932 | 7.62% | 95.00% | 100.00% | 0.9855GB/s | 221.61MB/s |
| `cupy_mean` | 0.249994 | 16.62% | 100.00% | 0.17% | 14.147GB/s | 52.166MB/s |
| `cupy_multiply__float_float64_float64` | 0.038603 | 5.92% | 100.00% | 100.00% | 1.4861GB/s | 236.63MB/s |
| `cupy_multiply__float64_float_float64` | 0.015621 | 5.10% | 100.00% | 100.00% | 1.2794GB/s | 203.70MB/s |
| `cupy_take` | 0.015622 | 6.37% | 40.00% | 100.00% | 63.183MB/s | 157.96MB/s |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 0.015623 | 7.16% | 50.00% | 50.00% | 1.1754GB/s | 354.64MB/s |
| `cupy_arange__int_int_int32` | 0.015624 | 4.49% | 0.00% | 100.00% | 1.0707GB/s | 170.34MB/s |
| `xxtrf4_set_info_ker(int, int*)` | 0.015616 | 3.74% | 0.00% | 12.50% | 908.52MB/s | 251.76MB/s |
| `cupy_cub_all_pass1` | 0.015624 | 5.34% | 12.50% | 3.13% | 294.64MB/s | 143.54MB/s |
| `cupy_cub_all_pass2` | 0.015624 | 5.34% | 3.13% | 3.13% | 883.99MB/s | 127.42MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 0.120195 | 7.42% | 93.75% | 25.00% | 1.8176GB/s | 140.77MB/s |
| `ridge_centred_gram_split_double` | 0.929626 | 96.89% | 77.23% | 0.00% | 12.024GB/s | 265.84MB/s |
| `cupy_subtract__float64_float64_float64` | 0.031153 | 7.58% | 78.04% | 71.30% | 1.7152GB/s | 365.15MB/s |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 0.027032 | 74.61% | 72.04% | 85.00% | 190.06MB/s | 108.61MB/s |
| `cupy_sum_with_dtype` | 0.249993 | 16.53% | 100.00% | 50.06% | 14.064GB/s | 97.367MB/s |
| `dtrsv_init(int*)` | 0.015613 | 1.89% | 0.00% | 12.50% | 167.98MB/s | 108.37MB/s |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 0.047970 | 3.58% | 50.00% | 100.00% | 559.68MB/s | 98.190MB/s |
| `copy_info_kernel(int, int*)` | 0.015615 | 2.82% | 0.00% | 12.50% | 622.81MB/s | 192.90MB/s |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 0.041145 | 56.23% | 83.33% | 100.00% | 2.4546GB/s | 135.86MB/s |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 0.124793 | 9.74% | 50.00% | 0.00% | 662.03MB/s | 47.549MB/s |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 0.046099 | 9.98% | 85.00% | 82.50% | 1.5564GB/s | 89.595MB/s |
| `cupy_true_divide__float64_float_float64` | 0.015622 | 5.82% | 62.50% | 62.50% | 1.0583GB/s | 169.74MB/s |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 0.041419 | 25.30% | 0.00% | 0.00% | 904.30MB/s | 176.70MB/s |
| `cupy_isfinite__float64_bool` | 0.015620 | 4.07% | 50.00% | 50.00% | 512.28MB/s | 146.37MB/s |
| `cupy_scatter_update` | 0.015625 | 8.32% | 100.00% | 25.00% | 1.6487GB/s | 258.62MB/s |
| `cupy_prepare_array_indexing` | 0.015623 | 7.07% | 100.00% | 100.00% | 1.3659GB/s | 258.09MB/s |
| `cupy_add__float64_float64_float64` | 0.015620 | 4.15% | 100.00% | 100.00% | 0.9953GB/s | 248.47MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 0.113341 | 5.43% | 100.00% | 25.00% | 197.55MB/s | 78.337MB/s |
| `cupy_add__float64_float_float64` | 0.015623 | 5.00% | 100.00% | 100.00% | 1.1442GB/s | 172.57MB/s |
| `cupy_copy__float64_float64` | 0.027190 | 6.25% | 59.72% | 62.50% | 1.0433GB/s | 439.24MB/s |
| `dtrsv_init_up(int*, int)` | 0.015627 | 3.23% | 0.00% | 12.50% | 777.96MB/s | 225.34MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Float32 design over the bus (2026-12-04)

HtoD was 35.6% of the device time. `fit_ridge_closed_form_dev(real="auto")` keeps a float32 design in float32 on the device (cupy converted it to float64 on the host first, doubling the bytes) and always carries the target in float64; the kernels widen each value to 64 bits, which is what the host does to the same float32 values, so the fit is unchanged (agreement 1e-6 relative in the test). The Gram buffer of the serial kernel is double precision. Float32 design, 16 columns, whole call:

| Rows | float64 upload | float32 upload |
|---|---|---|
| 200000 | 26.4 ms | 18.5 ms |
| 2000000 | 238.1 ms | 163.1 ms |

A float64 design (the probe classes standardise in float64 on purpose) is unchanged. Credit parsimony keeps its float64 target in the same `[1, design, y]` block, so it has no float32 path; its other re-upload (a new column subset per elimination call) needs a resident design shared by the calls and is left open.
