# `_sliced_inverse_regression_fe_twin_gpu` (GPU twin of ``_sliced_inverse_regression_fe._sir_fit``: the top SIR eigendirections of ``X`` against the slice labels.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `sir_fit_backend` (1000000 rows)

Device 63.22 ms per call (call returns after the result copy to the host), host kernel 61.44 ms per call; host / device = 0.97.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.100    0.025    0.185    0.046 D:\Temp\wt2\src\mlframe\feature_selection\filters\_sliced_inverse_regression_fe_twin_gpu.py:157(sir_fit_dev)
       20    0.030    0.002    0.030    0.002 {built-in method cupy._core.core.array}
        4    0.021    0.005    0.021    0.005 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fast_host_ops.py:22(_searchsorted_right_par)
        8    0.020    0.003    0.020    0.003 {method 'argsort' of 'cupy._core.core._ndarray_base' objects}
        4    0.019    0.005    0.019    0.005 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fast_host_quantile.py:74(_order_stats_f32)
        4    0.010    0.002    0.032    0.008 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_manipulation\add_remove.py:327(_unique_1d)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `sir_slice_sums_double` | 10 | 7.4101ms | 22.8 % |
| `sir_centred_cross_double` | 10 | 5.0329ms | 15.5 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 80 | 471.02us | 11.6 % |
| `cupy_bincount_kernel` | 10 | 792.60us | 2.4 % |
| `cupy_scatter_update` | 10 | 755.66us | 2.3 % |
| `cupy_take` | 20 | 273.30us | 1.7 % |
| `cupy_copy__int64_int64` | 20 | 169.92us | 1.1 % |
| `cupy_scan_naive` | 30 | 74.006us | 0.7 % |
| `cupy_copy__int32_int64` | 10 | 194.85us | 0.6 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 10 | 190.49us | 0.6 % |
| `cupy_copy__int64_int32` | 10 | 120.52us | 0.4 % |
| `_ZN3cub63CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_12006detail9transform16transform_kernelINS2_10policy_hubILb0EN4cuda3std3__45tupleIJN6thrust69THRUST_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200_NS17counting_iteratorIyNSA_11use_defaultESC_SC_EENSA_17constant_iteratorIxSC_SC_EEEEEE10policy1000EiNSA_7modulusIyEENSA_10device_ptrIyEEJSD_SF_EEEvT0_iT1_T2_DpNS2_10kernel_argIT3_EE` | 20 | 59.215us | 0.4 % |
| `cupy_getitem_mask` | 10 | 100.53us | 0.3 % |
| `cupy_not_equal__int64_int64_bool` | 10 | 96.466us | 0.3 % |
| `cupy_less__int64_int_bool` | 10 | 95.827us | 0.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 10 | 88.851us | 0.3 % |
| `cupy_subtract__int32_int_int32` | 10 | 84.870us | 0.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 83.852us | 0.3 % |
| `void steqr_ker<stedc_params_<double2, double, int=8, int=16, int=128>, double, int=0>(__int64, double2data_type*, double2data_type*, double*, __int64, int*, int*, __int64, __int64, double2data_type, double2data_type, int*, int)` | 10 | 83.340us | 0.3 % |
| `_unique_update_mask_equal_nan` | 10 | 82.963us | 0.3 % |
| `cupy_copy__bool_int32` | 10 | 70.291us | 0.2 % |
| `cupy_bsum_shfl` | 20 | 23.943us | 0.1 % |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 30 | 14.891us | 0.1 % |
| `cupy_cub_any_pass1` | 10 | 39.510us | 0.1 % |
| `void sytrd4_cta<sytrd_params<double, int=16, int=32, int=32, int=32, int=0, int=1, int=2>, int=1>(int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, int)` | 10 | 34.793us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 10 | 27.206us | 0.1 % |
| `void trsm_ln_up_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 20 | 9.6070us | 0.1 % |
| `void trsm_ln_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 20 | 7.8360us | 0.1 % |
| `cupy_copy__float64_float64` | 90 | 1.4010us | 0.0 % |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 30 | 3.7680us | 0.0 % |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 30 | 3.1730us | 0.0 % |
| `void potrf_alg2_cta_upper<double, double, int=32>(int, int, double*, __int64, int*)` | 10 | 8.8830us | 0.0 % |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 10 | 7.7850us | 0.0 % |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 30 | 2.5470us | 0.0 % |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 10 | 6.5880us | 0.0 % |
| `void ormqr_cta_kernel<double, int=4, int=1>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 10 | 6.4610us | 0.0 % |
| `copy_info_kernel(int, int*)` | 60 | 1.0340us | 0.0 % |
| `cupy_sum` | 20 | 2.7820us | 0.0 % |
| `void gemm_kernel2x2_core<double, bool=0, bool=0, bool=0, bool=0, bool=1>(double*, double const *, double const *, int, int, int, int, int, int, double*, double*, double, double, int)` | 10 | 4.9980us | 0.0 % |
| `cupy_true_divide__float64_float_float64` | 30 | 1.6160us | 0.0 % |
| `void scale_max<double, int=32, int=32, int=1>(__int64, __int64, double*, double*, double*, int*)` | 10 | 4.0540us | 0.0 % |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 30 | 1.1700us | 0.0 % |
| `cupy_add__float64_float64_float64` | 20 | 1.7280us | 0.0 % |
| `dtrsv_init(int*)` | 30 | 1.1370us | 0.0 % |
| `dtrsv_init_up(int*, int)` | 30 | 1.1260us | 0.0 % |
| `xxtrf4_set_info_ker(int, int*)` | 30 | 1.0980us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 3.2510us | 0.0 % |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 30 | 980ns | 0.0 % |
| `cupy_fill` | 20 | 1.4560us | 0.0 % |
| `void lansy_M_stage1<double, double, int=8>(__int64, double const *, __int64, double*, int)` | 10 | 2.8220us | 0.0 % |
| `void epilogue<sytrd_params<double, int=32, int=8, int=512, int=32, int=16, int=1, int=2>, int=128, int=1, int=1>(int, int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, doubledata_type*, int, int)` | 10 | 2.7710us | 0.0 % |
| `void lansy_M_stage2<double, int=8>(__int64, double*)` | 10 | 2.5720us | 0.0 % |
| `cupy_cub_any_pass2` | 10 | 2.4220us | 0.0 % |
| `cupy_true_divide__float64_float64_float64` | 10 | 2.3770us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 10 | 2.2690us | 0.0 % |
| `cupy_cub_all_pass1` | 10 | 2.2170us | 0.0 % |
| `cupy_cub_all_pass2` | 10 | 2.1400us | 0.0 % |
| `cupy_copy__int64_float64` | 10 | 1.9260us | 0.0 % |
| `cupy_subtract__float64_float64_float64` | 10 | 1.8590us | 0.0 % |
| `cupy_tril_kernel` | 10 | 1.7790us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 10 | 1.7400us | 0.0 % |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 10 | 1.7150us | 0.0 % |
| `cupy_isfinite__float64_bool` | 10 | 1.7120us | 0.0 % |
| `potrf_alg2_reset_info(int*)` | 10 | 1.6060us | 0.0 % |
| `cupy_multiply__float64_float_float64` | 10 | 1.5580us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 10 | 1.5450us | 0.0 % |
| `void scale_max<double, int=32, int=128, int=0>(__int64, __int64, double*, double*, double*, int*)` | 10 | 1.5390us | 0.0 % |
| `potrf_alg2_set_info(int, int, int*)` | 10 | 1.4270us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 10 | 1.3980us | 0.0 % |
| `xx_set_info_ker(int, int*, int)` | 10 | 1.1740us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 80 | 471.02us | 93.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 10 | 190.49us | 4.8 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 10 | 27.206us | 0.7 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 10 | 2.2690us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 83.852us | 96.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 3.2510us | 3.7 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 10 | 88.851us | 98.5 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 10 | 1.3980us | 1.6 % |
| `[CUDA memcpy HtoD]` | 20 | 5.8721ms | 36.1 % |
| `[CUDA memcpy DtoD]` | 30 | 19.882us | 0.2 % |
| `[CUDA memset]` | 180 | 1.5910us | 0.1 % |
| `[CUDA memcpy DtoH]` | 80 | 1.0680us | 0.0 % |
| `[CUDA memset]` | 100 | 2.3030us | 0.6 % |

Launches per call: 136.0 kernel launches (1360 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `void trsm_ln_up_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 0.062479 | 13.72% | 73.53% | 90.28% | 3.2000GB/s | 70.607MB/s |
| `cupy_copy__int32_int64` | 0.890101 | 97.39% | 100.00% | 100.00% | 30.461GB/s | 58.103GB/s |
| `void sytrd4_cta<sytrd_params<double, int=16, int=32, int=32, int=32, int=0, int=1, int=2>, int=1>(int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, int)` | 0.249538 | 15.53% | 42.86% | 30.42% | 1.2678GB/s | 38.774MB/s |
| `cupy_sum` | 0.248535 | 8.10% | 62.50% | 62.50% | 4.5946GB/s | 137.16MB/s |
| `cupy_multiply__float64_float64_float64` | 0.046641 | 6.17% | 97.83% | 100.00% | 1.4433GB/s | 314.91MB/s |
| `cupy_less__int64_int_bool` | 0.868721 | 95.63% | 100.00% | 100.00% | 77.687GB/s | 12.760GB/s |
| `void scale_max<double, int=32, int=128, int=0>(__int64, __int64, double*, double*, double*, int*)` | 0.047199 | 5.15% | 75.00% | 56.25% | 1.8626GB/s | 259.74MB/s |
| `cupy_multiply__float64_float_float64` | 0.031191 | 5.01% | 100.00% | 100.00% | 1.6779GB/s | 267.97MB/s |
| `xxtrf4_set_info_ker(int, int*)` | 0.015623 | 3.18% | 0.00% | 12.50% | 4.3912GB/s | 271.77MB/s |
| `cupy_copy__int64_float64` | 0.015619 | 5.20% | 83.33% | 83.33% | 3.0582GB/s | 218.58MB/s |
| `cupy_cub_all_pass1` | 0.015622 | 6.93% | 6.25% | 3.13% | 1.3786GB/s | 169.40MB/s |
| `cupy_cub_all_pass2` | 0.015625 | 5.50% | 3.13% | 3.13% | 5.1014GB/s | 130.99MB/s |
| `cupy_copy__bool_int32` | 0.838015 | 95.99% | 100.00% | 100.00% | 15.182GB/s | 57.267GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 0.374429 | 97.16% | 100.00% | 0.00% | 41.687GB/s | 2.2129GB/s |
| `potrf_alg2_set_info(int, int, int*)` | 0.015620 | 4.61% | 0.00% | 12.50% | 1.0768GB/s | 183.78MB/s |
| `cupy_subtract__int32_int_int32` | 0.880439 | 94.24% | 100.00% | 100.00% | 43.613GB/s | 42.631GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 0.240924 | 96.01% | 99.94% | 98.86% | 43.143GB/s | 42.436GB/s |
| `sir_slice_sums_double` | 0.496960 | 99.24% | 27.08% | 0.00% | 15.242GB/s | 223.09MB/s |
| `cupy_subtract__float64_float64_float64` | 0.046577 | 6.35% | 100.00% | 100.00% | 3.9105GB/s | 316.56MB/s |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 0.017525 | 59.32% | 60.56% | 75.00% | 1.4998GB/s | 62.063MB/s |
| `cupy_cub_any_pass1` | 0.912330 | 88.92% | 25.00% | 3.13% | 28.172GB/s | 10.183GB/s |
| `cupy_cub_any_pass2` | 0.246493 | 6.74% | 23.88% | 3.13% | 7.6882GB/s | 240.04MB/s |
| `dtrsv_init(int*)` | 0.015617 | 3.54% | 0.00% | 16.67% | 3.4808GB/s | 275.41MB/s |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 0.054427 | 4.37% | 50.00% | 100.00% | 8.5721GB/s | 233.18MB/s |
| `cupy_copy__int64_int64` | 0.902777 | 96.77% | 100.00% | 100.00% | 45.517GB/s | 44.162GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 0.596846 | 95.12% | 100.62% | 99.38% | 42.697GB/s | 41.042GB/s |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 0.020844 | 52.33% | 83.33% | 100.00% | 2.0860GB/s | 172.41MB/s |
| `_unique_update_mask_equal_nan` | 0.860869 | 96.17% | 50.00% | 50.00% | 18.889GB/s | 16.149GB/s |
| `cupy_true_divide__float64_float64_float64` | 0.046701 | 7.46% | 97.83% | 100.00% | 2.2466GB/s | 221.65MB/s |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 0.124055 | 5.84% | 100.00% | 100.00% | 2.0902GB/s | 229.99MB/s |
| `_ZN3cub63CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_12006detail9transform16transform_kernelINS2_10policy_hubILb0EN4cuda3std3__45tupleIJN6thrust69THRUST_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200_NS17counting_iteratorIyNSA_11use_defaultESC_SC_EENSA_17constant_iteratorIxSC_SC_EEEEEE10policy1000EiNSA_7modulusIyEENSA_10device_ptrIyEEJSD_SF_EEEvT0_iT1_T2_DpNS2_10kernel_argIT3_EE` | 0.473509 | 51.37% | 0.00% | 100.00% | 306.02MB/s | 88.208GB/s |
| `xx_set_info_ker(int, int*, int)` | 0.118250 | 2.79% | 0.00% | 12.50% | 7.8193GB/s | 201.37MB/s |
| `cupy_true_divide__float64_float_float64` | 0.020793 | 5.58% | 94.44% | 94.44% | 1.9470GB/s | 213.61MB/s |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 0.020800 | 18.94% | 0.00% | 0.00% | 4.2448GB/s | 181.33MB/s |
| `cupy_isfinite__float64_bool` | 0.015619 | 5.61% | 50.00% | 25.00% | 2.9241GB/s | 283.19MB/s |
| `cupy_scatter_update` | 0.662132 | 96.73% | 100.00% | 27.85% | 27.175GB/s | 45.252GB/s |
| `cupy_bincount_kernel` | 0.835017 | 99.44% | 100.00% | 0.00% | 14.537GB/s | 724.93MB/s |
| `potrf_alg2_reset_info(int*)` | 0.015623 | 5.95% | 12.50% | 12.50% | 3.5919GB/s | 226.15MB/s |
| `cupy_add__float64_float64_float64` | 0.031146 | 5.91% | 100.00% | 100.00% | 3.8731GB/s | 255.75MB/s |
| `void steqr_ker<stedc_params_<double2, double, int=8, int=16, int=128>, double, int=0>(__int64, double2data_type*, double2data_type*, double*, __int64, int*, int*, __int64, __int64, double2data_type, double2data_type, int*, int)` | 0.015625 | 15.40% | 93.75% | 98.81% | 1.4086GB/s | 12.383MB/s |
| `void trsm_ln_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 0.062475 | 12.48% | 88.46% | 90.28% | 2.7842GB/s | 81.586MB/s |
| `void potrf_alg2_cta_upper<double, double, int=32>(int, int, double*, __int64, int*)` | 0.497114 | 13.10% | 25.00% | 25.00% | 1.2388GB/s | 68.976MB/s |
| `cupy_copy__int64_int32` | 0.882862 | 97.57% | 50.00% | 100.00% | 59.921GB/s | 29.313GB/s |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 0.045150 | 10.45% | 55.00% | 70.83% | 4.9027GB/s | 107.17MB/s |
| `cupy_getitem_mask` | 0.857354 | 96.82% | 99.95% | 25.00% | 11.455GB/s | 5.0443GB/s |
| `cupy_fill` | 0.015622 | 4.04% | 0.00% | 14.06% | 4.3893GB/s | 240.30MB/s |
| `cupy_scan_naive` | 0.468270 | 43.36% | 63.89% | 83.23% | 8.2266GB/s | 26.864GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 0.061933 | 20.64% | 0.00% | 99.46% | 2.8160GB/s | 342.04MB/s |
| `sir_centred_cross_double` | 0.845212 | 97.60% | 100.00% | 0.00% | 14.768GB/s | 625.28MB/s |
| `cupy_multiply__float_float64_float64` | 0.031159 | 5.37% | 100.00% | 100.00% | 6.1831GB/s | 325.01MB/s |
| `cupy_take` | 0.457623 | 54.35% | 59.94% | 100.00% | 74.384GB/s | 17.201GB/s |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 0.015624 | 8.49% | 50.00% | 50.00% | 5.9899GB/s | 226.40MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 0.165385 | 40.44% | 100.00% | 100.00% | 8.6442GB/s | 389.04MB/s |
| `cupy_tril_kernel` | 0.031209 | 5.25% | 75.00% | 100.00% | 3.8048GB/s | 404.52MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 0.123534 | 8.07% | 100.00% | 25.00% | 5.1278GB/s | 121.81MB/s |
| `void lansy_M_stage1<double, double, int=8>(__int64, double const *, __int64, double*, int)` | 0.164945 | 50.34% | 75.00% | 25.00% | 2.5396GB/s | 129.41MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 0.706614 | 96.69% | 50.01% | 25.00% | 86.656GB/s | 4.6164GB/s |
| `copy_info_kernel(int, int*)` | 0.015622 | 3.18% | 0.00% | 12.50% | 3.6898GB/s | 176.03MB/s |
| `void gemm_kernel2x2_core<double, bool=0, bool=0, bool=0, bool=0, bool=1>(double*, double const *, double const *, int, int, int, int, int, int, double*, double*, double, double, int)` | 0.031238 | 9.47% | 100.00% | 100.00% | 11.558GB/s | 207.67MB/s |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 0.124719 | 9.70% | 50.00% | 0.00% | 3.3843GB/s | 92.530MB/s |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 0.044545 | 9.84% | 75.00% | 70.83% | 2.0476GB/s | 90.507MB/s |
| `void scale_max<double, int=32, int=32, int=1>(__int64, __int64, double*, double*, double*, int*)` | 0.015623 | 9.73% | 93.75% | 80.00% | 4.8278GB/s | 94.885MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 0.124955 | 15.23% | 25.00% | 100.00% | 4.7865GB/s | 26.955MB/s |
| `cupy_bsum_shfl` | 0.451866 | 60.21% | 49.92% | 12.50% | 24.508GB/s | 9.2196GB/s |
| `void ormqr_cta_kernel<double, int=4, int=1>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 0.124448 | 11.79% | 87.50% | 87.50% | 1.8841GB/s | 87.200MB/s |
| `cupy_not_equal__int64_int64_bool` | 0.875477 | 97.36% | 94.12% | 100.00% | 78.981GB/s | 12.695GB/s |
| `void epilogue<sytrd_params<double, int=32, int=8, int=512, int=32, int=16, int=1, int=2>, int=128, int=1, int=1>(int, int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, doubledata_type*, int, int)` | 0.039817 | 7.98% | 51.14% | 50.00% | 4.6948GB/s | 256.20MB/s |
| `cupy_copy__float64_float64` | 0.027633 | 5.17% | 100.00% | 66.67% | 4.3897GB/s | 411.32MB/s |
| `dtrsv_init_up(int*, int)` | 0.015616 | 3.03% | 0.00% | 16.67% | 2.8286GB/s | 278.58MB/s |
| `void lansy_M_stage2<double, int=8>(__int64, double*)` | 0.122963 | 7.63% | 100.00% | 25.00% | 1.6837GB/s | 139.72MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Host partition floor (2026-12-04)

The slice partition of `y` was the floor of both the host and the device paths (about 50 ms at 1M rows). Three costs, all on the host: `np.quantile` (introselect on one core, 29 ms), `np.unique(slice_ids)` (36 ms) and `np.searchsorted(uniq, slice_ids)` (40 ms). `_fast_host_quantile.finite_quantile` takes the same order statistics by two parallel passes (a 16-bit order-key histogram, then a gather of the few wanted bins) and returns numpy's values exactly (continuous, tied, heavy-tailed, signed-zero and constant columns, float32 and float64; a column whose wanted bins hold more than half the rows is left to numpy); `dense_relabel` replaces the sort and the binary search by an occupancy count and a table lookup for a small id range.

| 1M rows | numpy | new |
|---|---|---|
| `np.quantile`, 11 points, float32 | 28 ms | 4.2 ms |
| `np.quantile`, 11 points, float64 | 30 ms | 6.7 ms |
| `np.unique` + `np.searchsorted` of the slice ids | 76 ms | 4 ms |
| host `_sir_fit`, 8 columns | 145.6 ms | 93.0 ms |
| host `_sir_fit`, 24 columns | 354.4 ms | 302.4 ms |

Constant and heavily tied columns pay one wasted histogram pass before numpy serves them (9 to 15 ms against 9 ms at 1M rows). `_quantile_bin` shares the quantile kernel, so every host equi-frequency binning of a large all-finite column gets it.
