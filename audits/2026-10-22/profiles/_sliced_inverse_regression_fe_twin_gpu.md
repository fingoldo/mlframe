# `_sliced_inverse_regression_fe_twin_gpu` (GPU twin of ``_sliced_inverse_regression_fe._sir_fit``: the top SIR eigendirections of ``X`` against the slice labels.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `sir_fit_backend` (1000000 rows)

Device 81.17 ms per call (call returns after the result copy to the host), host kernel 113.23 ms per call; host / device = 1.39.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.103    0.026    0.103    0.026 {method 'partition' of 'numpy.ndarray' objects}
        4    0.091    0.023    0.167    0.042 D:\Temp\wt2\src\mlframe\feature_selection\filters\_sliced_inverse_regression_fe_twin_gpu.py:157(sir_fit_dev)
       20    0.028    0.001    0.028    0.001 {built-in method cupy._core.core.array}
        8    0.021    0.003    0.021    0.003 {method 'argsort' of 'cupy._core.core._ndarray_base' objects}
        4    0.017    0.004    0.017    0.004 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fast_host_ops.py:22(_searchsorted_right_par)
        8    0.009    0.001    0.009    0.001 {built-in method numpy.ascontiguousarray}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `sir_slice_sums_double` | 10 | 7.0530ms | 23.2 % |
| `sir_centred_cross_double` | 10 | 4.8779ms | 16.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 80 | 357.15us | 9.4 % |
| `cupy_bincount_kernel` | 10 | 591.34us | 1.9 % |
| `cupy_scatter_update` | 10 | 541.17us | 1.8 % |
| `cupy_take` | 20 | 240.68us | 1.6 % |
| `cupy_copy__int64_int64` | 20 | 164.97us | 1.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 10 | 191.83us | 0.6 % |
| `cupy_scan_naive` | 30 | 51.237us | 0.5 % |
| `cupy_copy__int32_int64` | 10 | 123.24us | 0.4 % |
| `cupy_copy__int64_int32` | 10 | 116.92us | 0.4 % |
| `cupy_getitem_mask` | 10 | 100.80us | 0.3 % |
| `_ZN3cub63CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_12006detail9transform16transform_kernelINS2_10policy_hubILb0EN4cuda3std3__45tupleIJN6thrust69THRUST_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200_NS17counting_iteratorIyNSA_11use_defaultESC_SC_EENSA_17constant_iteratorIxSC_SC_EEEEEE10policy1000EiNSA_7modulusIyEENSA_10device_ptrIyEEJSD_SF_EEEvT0_iT1_T2_DpNS2_10kernel_argIT3_EE` | 20 | 48.798us | 0.3 % |
| `cupy_less__int64_int_bool` | 10 | 94.662us | 0.3 % |
| `cupy_not_equal__int64_int64_bool` | 10 | 94.076us | 0.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 10 | 88.777us | 0.3 % |
| `cupy_subtract__int32_int_int32` | 10 | 84.102us | 0.3 % |
| `void steqr_ker<stedc_params_<double2, double, int=8, int=16, int=128>, double, int=0>(__int64, double2data_type*, double2data_type*, double*, __int64, int*, int*, __int64, __int64, double2data_type, double2data_type, int*, int)` | 10 | 83.580us | 0.3 % |
| `_unique_update_mask_equal_nan` | 10 | 82.473us | 0.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 81.254us | 0.3 % |
| `cupy_copy__bool_int32` | 10 | 70.403us | 0.2 % |
| `cupy_bsum_shfl` | 20 | 23.721us | 0.2 % |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 30 | 14.856us | 0.1 % |
| `cupy_cub_any_pass1` | 10 | 39.628us | 0.1 % |
| `void sytrd4_cta<sytrd_params<double, int=16, int=32, int=32, int=32, int=0, int=1, int=2>, int=1>(int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, int)` | 10 | 34.793us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 10 | 27.231us | 0.1 % |
| `void trsm_ln_up_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 20 | 9.6250us | 0.1 % |
| `void trsm_ln_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 20 | 7.8940us | 0.1 % |
| `cupy_copy__float64_float64` | 90 | 1.3690us | 0.0 % |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 30 | 3.6570us | 0.0 % |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 30 | 3.0160us | 0.0 % |
| `void potrf_alg2_cta_upper<double, double, int=32>(int, int, double*, __int64, int*)` | 10 | 8.8990us | 0.0 % |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 10 | 7.8550us | 0.0 % |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 30 | 2.4850us | 0.0 % |
| `cupy_sum` | 20 | 3.5400us | 0.0 % |
| `void ormqr_cta_kernel<double, int=4, int=1>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 10 | 6.5150us | 0.0 % |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 10 | 6.4890us | 0.0 % |
| `copy_info_kernel(int, int*)` | 60 | 1.0060us | 0.0 % |
| `void gemm_kernel2x2_core<double, bool=0, bool=0, bool=0, bool=0, bool=1>(double*, double const *, double const *, int, int, int, int, int, int, double*, double*, double, double, int)` | 10 | 4.9820us | 0.0 % |
| `cupy_true_divide__float64_float_float64` | 30 | 1.5710us | 0.0 % |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 30 | 1.4690us | 0.0 % |
| `void scale_max<double, int=32, int=32, int=1>(__int64, __int64, double*, double*, double*, int*)` | 10 | 4.1720us | 0.0 % |
| `dtrsv_init(int*)` | 30 | 1.2040us | 0.0 % |
| `cupy_add__float64_float64_float64` | 20 | 1.7020us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 3.2730us | 0.0 % |
| `dtrsv_init_up(int*, int)` | 30 | 1.0860us | 0.0 % |
| `xxtrf4_set_info_ker(int, int*)` | 30 | 1.0450us | 0.0 % |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 30 | 979ns | 0.0 % |
| `cupy_fill` | 20 | 1.4230us | 0.0 % |
| `void epilogue<sytrd_params<double, int=32, int=8, int=512, int=32, int=16, int=1, int=2>, int=128, int=1, int=1>(int, int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, doubledata_type*, int, int)` | 10 | 2.7550us | 0.0 % |
| `void lansy_M_stage1<double, double, int=8>(__int64, double const *, __int64, double*, int)` | 10 | 2.7160us | 0.0 % |
| `void lansy_M_stage2<double, int=8>(__int64, double*)` | 10 | 2.5600us | 0.0 % |
| `cupy_multiply__float64_float_float64` | 10 | 2.4670us | 0.0 % |
| `cupy_cub_any_pass2` | 10 | 2.4280us | 0.0 % |
| `cupy_true_divide__float64_float64_float64` | 10 | 2.3450us | 0.0 % |
| `cupy_cub_all_pass1` | 10 | 2.3320us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 10 | 2.2880us | 0.0 % |
| `cupy_cub_all_pass2` | 10 | 2.0350us | 0.0 % |
| `cupy_copy__int64_float64` | 10 | 1.8840us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 10 | 1.8710us | 0.0 % |
| `cupy_subtract__float64_float64_float64` | 10 | 1.8390us | 0.0 % |
| `cupy_isfinite__float64_bool` | 10 | 1.8240us | 0.0 % |
| `cupy_tril_kernel` | 10 | 1.8080us | 0.0 % |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 10 | 1.7280us | 0.0 % |
| `potrf_alg2_reset_info(int*)` | 10 | 1.6220us | 0.0 % |
| `void scale_max<double, int=32, int=128, int=0>(__int64, __int64, double*, double*, double*, int*)` | 10 | 1.5130us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 10 | 1.4080us | 0.0 % |
| `potrf_alg2_set_info(int, int, int*)` | 10 | 1.3850us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 10 | 1.3820us | 0.0 % |
| `xx_set_info_ker(int, int*, int)` | 10 | 1.1610us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 80 | 357.15us | 92.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 10 | 191.83us | 6.2 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 10 | 27.231us | 0.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 10 | 2.2880us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 81.254us | 96.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 3.2730us | 3.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 10 | 88.777us | 98.4 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 10 | 1.4080us | 1.6 % |
| `[CUDA memcpy HtoD]` | 20 | 5.8320ms | 38.4 % |
| `[CUDA memcpy DtoD]` | 30 | 19.848us | 0.2 % |
| `[CUDA memset]` | 180 | 1.6210us | 0.1 % |
| `[CUDA memcpy DtoH]` | 80 | 1.6440us | 0.0 % |
| `[CUDA memset]` | 100 | 2.4500us | 0.8 % |

Launches per call: 136.0 kernel launches (1360 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `void trsm_ln_up_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 0.062479 | 12.30% | 73.53% | 90.28% | 891.95MB/s | 72.290MB/s |
| `cupy_copy__int32_int64` | 0.889611 | 96.16% | 100.00% | 100.00% | 29.877GB/s | 59.375GB/s |
| `void sytrd4_cta<sytrd_params<double, int=16, int=32, int=32, int=32, int=0, int=1, int=2>, int=1>(int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, int)` | 0.249549 | 15.59% | 42.86% | 30.42% | 182.99MB/s | 58.556MB/s |
| `cupy_sum` | 0.248496 | 8.21% | 62.50% | 62.50% | 1.0638GB/s | 466.27MB/s |
| `cupy_multiply__float64_float64_float64` | 0.046639 | 5.29% | 97.83% | 100.00% | 1.1660GB/s | 442.50MB/s |
| `cupy_less__int64_int_bool` | 0.872328 | 93.48% | 100.00% | 100.00% | 75.814GB/s | 12.714GB/s |
| `void scale_max<double, int=32, int=128, int=0>(__int64, __int64, double*, double*, double*, int*)` | 0.044718 | 4.55% | 75.00% | 56.25% | 986.42MB/s | 176.00MB/s |
| `cupy_multiply__float64_float_float64` | 0.031156 | 4.75% | 100.00% | 100.00% | 1.0633GB/s | 415.82MB/s |
| `xxtrf4_set_info_ker(int, int*)` | 0.015621 | 3.16% | 0.00% | 12.50% | 857.18MB/s | 330.84MB/s |
| `cupy_copy__int64_float64` | 0.015620 | 4.95% | 83.33% | 83.33% | 879.36MB/s | 594.50MB/s |
| `cupy_cub_all_pass1` | 0.015623 | 6.66% | 6.25% | 3.13% | 1.1526GB/s | 394.62MB/s |
| `cupy_cub_all_pass2` | 0.015619 | 5.01% | 3.13% | 3.13% | 980.81MB/s | 149.74MB/s |
| `cupy_copy__bool_int32` | 0.835953 | 95.92% | 100.00% | 100.00% | 15.188GB/s | 59.744GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 0.374663 | 97.96% | 100.00% | 0.00% | 38.812GB/s | 2.2174GB/s |
| `potrf_alg2_set_info(int, int, int*)` | 0.015617 | 4.18% | 0.00% | 12.50% | 932.69MB/s | 242.50MB/s |
| `cupy_subtract__int32_int_int32` | 0.879498 | 96.88% | 100.00% | 100.00% | 41.840GB/s | 41.345GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 0.241036 | 96.06% | 99.95% | 98.86% | 42.739GB/s | 43.323GB/s |
| `sir_slice_sums_double` | 0.496919 | 99.49% | 27.08% | 0.00% | 13.813GB/s | 173.44MB/s |
| `cupy_subtract__float64_float64_float64` | 0.046650 | 6.52% | 100.00% | 100.00% | 1.1425GB/s | 618.68MB/s |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 0.017481 | 60.03% | 60.56% | 75.00% | 237.81MB/s | 82.261MB/s |
| `cupy_cub_any_pass1` | 0.911468 | 89.03% | 25.00% | 3.13% | 25.236GB/s | 11.126GB/s |
| `cupy_cub_any_pass2` | 0.247040 | 7.88% | 23.88% | 3.13% | 1.3588GB/s | 458.63MB/s |
| `dtrsv_init(int*)` | 0.015619 | 3.00% | 0.00% | 16.67% | 705.37MB/s | 335.81MB/s |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 0.054987 | 4.23% | 50.00% | 100.00% | 910.51MB/s | 256.77MB/s |
| `cupy_copy__int64_int64` | 0.899027 | 97.56% | 100.00% | 100.00% | 45.689GB/s | 45.220GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 0.596245 | 94.52% | 99.10% | 99.38% | 42.996GB/s | 42.095GB/s |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 0.020846 | 42.14% | 83.33% | 100.00% | 1.0901GB/s | 162.54MB/s |
| `_unique_update_mask_equal_nan` | 0.859612 | 96.31% | 50.00% | 50.00% | 16.001GB/s | 15.912GB/s |
| `cupy_true_divide__float64_float64_float64` | 0.046711 | 6.07% | 97.83% | 100.00% | 1.5407GB/s | 246.19MB/s |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 0.124066 | 5.06% | 100.00% | 100.00% | 1.3840GB/s | 622.00MB/s |
| `_ZN3cub63CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_12006detail9transform16transform_kernelINS2_10policy_hubILb0EN4cuda3std3__45tupleIJN6thrust69THRUST_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200_NS17counting_iteratorIyNSA_11use_defaultESC_SC_EENSA_17constant_iteratorIxSC_SC_EEEEEE10policy1000EiNSA_7modulusIyEENSA_10device_ptrIyEEJSD_SF_EEEvT0_iT1_T2_DpNS2_10kernel_argIT3_EE` | 0.474367 | 50.75% | 0.00% | 100.00% | 96.320MB/s | 89.601GB/s |
| `xx_set_info_ker(int, int*, int)` | 0.119982 | 2.89% | 0.00% | 12.50% | 1.1250GB/s | 221.95MB/s |
| `cupy_true_divide__float64_float_float64` | 0.020800 | 4.90% | 94.44% | 94.44% | 0.9920GB/s | 475.14MB/s |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 0.020795 | 17.47% | 0.00% | 0.00% | 451.45MB/s | 112.41MB/s |
| `cupy_isfinite__float64_bool` | 0.015623 | 5.50% | 50.00% | 25.00% | 1.0221GB/s | 323.28MB/s |
| `cupy_scatter_update` | 0.660940 | 99.19% | 100.00% | 28.14% | 27.504GB/s | 47.695GB/s |
| `cupy_bincount_kernel` | 0.840959 | 97.21% | 100.00% | 0.00% | 12.704GB/s | 1.1763GB/s |
| `potrf_alg2_reset_info(int*)` | 0.015621 | 4.18% | 12.50% | 12.50% | 983.13MB/s | 216.47MB/s |
| `cupy_add__float64_float64_float64` | 0.031185 | 5.61% | 100.00% | 100.00% | 1.1386GB/s | 522.32MB/s |
| `void steqr_ker<stedc_params_<double2, double, int=8, int=16, int=128>, double, int=0>(__int64, double2data_type*, double2data_type*, double*, __int64, int*, int*, __int64, __int64, double2data_type, double2data_type, int*, int)` | 0.015625 | 15.99% | 93.75% | 98.81% | 186.71MB/s | 85.237MB/s |
| `void trsm_ln_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 0.062475 | 13.13% | 88.46% | 90.28% | 0.9997GB/s | 309.44MB/s |
| `void potrf_alg2_cta_upper<double, double, int=32>(int, int, double*, __int64, int*)` | 0.497121 | 10.92% | 25.00% | 25.00% | 510.20MB/s | 196.94MB/s |
| `cupy_copy__int64_int32` | 0.882398 | 97.86% | 50.00% | 100.00% | 60.829GB/s | 30.302GB/s |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 0.045593 | 11.13% | 55.00% | 70.83% | 1.4696GB/s | 375.92MB/s |
| `cupy_getitem_mask` | 0.856389 | 97.04% | 99.95% | 25.00% | 11.151GB/s | 5.1763GB/s |
| `cupy_fill` | 0.015620 | 4.27% | 0.00% | 14.06% | 927.77MB/s | 558.08MB/s |
| `cupy_scan_naive` | 0.468502 | 44.67% | 63.89% | 83.23% | 6.9895GB/s | 26.969GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 0.061854 | 19.40% | 0.00% | 99.46% | 827.81MB/s | 1.6830GB/s |
| `sir_centred_cross_double` | 0.844539 | 98.79% | 100.00% | 0.00% | 12.779GB/s | 230.74MB/s |
| `cupy_multiply__float_float64_float64` | 0.031118 | 4.71% | 100.00% | 100.00% | 1.0254GB/s | 565.70MB/s |
| `cupy_take` | 0.456910 | 54.50% | 59.94% | 100.00% | 74.265GB/s | 17.289GB/s |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 0.015624 | 7.70% | 50.00% | 50.00% | 1.2408GB/s | 343.90MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 0.165268 | 39.32% | 100.00% | 100.00% | 2.9102GB/s | 180.04MB/s |
| `cupy_tril_kernel` | 0.031205 | 5.67% | 75.00% | 100.00% | 1.1686GB/s | 253.22MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 0.123327 | 8.50% | 100.00% | 25.00% | 2.5425GB/s | 708.89MB/s |
| `void lansy_M_stage1<double, double, int=8>(__int64, double const *, __int64, double*, int)` | 0.164851 | 42.06% | 75.00% | 25.00% | 957.74MB/s | 137.34MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 0.712333 | 94.68% | 50.01% | 25.00% | 84.420GB/s | 4.8113GB/s |
| `copy_info_kernel(int, int*)` | 0.015614 | 2.45% | 0.00% | 12.50% | 585.61MB/s | 148.16MB/s |
| `void gemm_kernel2x2_core<double, bool=0, bool=0, bool=0, bool=0, bool=1>(double*, double const *, double const *, int, int, int, int, int, int, double*, double*, double, double, int)` | 0.031222 | 10.26% | 100.00% | 100.00% | 1.4760GB/s | 122.10MB/s |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 0.124731 | 9.29% | 50.00% | 0.00% | 937.46MB/s | 64.860MB/s |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 0.044037 | 9.77% | 75.00% | 70.83% | 936.01MB/s | 75.846MB/s |
| `void scale_max<double, int=32, int=32, int=1>(__int64, __int64, double*, double*, double*, int*)` | 0.015624 | 6.98% | 93.75% | 80.00% | 1.2197GB/s | 143.71MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 0.124956 | 14.33% | 25.00% | 100.00% | 507.14MB/s | 24.615MB/s |
| `cupy_bsum_shfl` | 0.450078 | 60.11% | 49.92% | 12.50% | 21.755GB/s | 10.210GB/s |
| `void ormqr_cta_kernel<double, int=4, int=1>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 0.124439 | 12.00% | 87.50% | 87.50% | 811.97MB/s | 250.87MB/s |
| `cupy_not_equal__int64_int64_bool` | 0.877168 | 97.41% | 94.12% | 100.00% | 76.914GB/s | 13.003GB/s |
| `void epilogue<sytrd_params<double, int=32, int=8, int=512, int=32, int=16, int=1, int=2>, int=128, int=1, int=1>(int, int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, doubledata_type*, int, int)` | 0.040166 | 7.71% | 51.14% | 50.00% | 1.0585GB/s | 314.61MB/s |
| `cupy_copy__float64_float64` | 0.027740 | 5.25% | 100.00% | 66.67% | 1.1946GB/s | 517.07MB/s |
| `dtrsv_init_up(int*, int)` | 0.015614 | 3.05% | 0.00% | 16.67% | 604.38MB/s | 277.01MB/s |
| `void lansy_M_stage2<double, int=8>(__int64, double*)` | 0.122973 | 6.39% | 100.00% | 25.00% | 1.1562GB/s | 145.72MB/s |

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
