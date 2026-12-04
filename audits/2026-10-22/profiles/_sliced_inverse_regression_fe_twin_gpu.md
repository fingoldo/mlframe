# `_sliced_inverse_regression_fe_twin_gpu` (GPU twin of ``_sliced_inverse_regression_fe._sir_fit``: the top SIR eigendirections of ``X`` against the slice labels.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `sir_fit_backend` (1000000 rows)

Device 400.13 ms per call (call returns after the result copy to the host), host kernel 288.27 ms per call; host / device = 0.72.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    1.371    0.343    1.495    0.374 D:\Temp\wt2\src\mlframe\feature_selection\filters\_sliced_inverse_regression_fe_twin_gpu.py:106(sir_fit_dev)
        4    0.107    0.027    0.107    0.027 {method 'partition' of 'numpy.ndarray' objects}
        8    0.060    0.008    0.060    0.008 {method 'argsort' of 'cupy._core.core._ndarray_base' objects}
       20    0.031    0.002    0.032    0.002 {built-in method cupy._core.core.array}
        4    0.024    0.006    0.024    0.006 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fast_host_ops.py:22(_searchsorted_right_par)
        8    0.008    0.001    0.008    0.001 {built-in method numpy.ascontiguousarray}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `sir_mats_double` | 10 | 165.93ms | 47.4 % |
| `sir_slice_mean_double` | 10 | 164.04ms | 46.8 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 80 | 371.08us | 0.8 % |
| `sir_colmean_double` | 10 | 1.2470ms | 0.4 % |
| `cupy_take` | 20 | 298.24us | 0.2 % |
| `cupy_bincount_kernel` | 10 | 590.91us | 0.2 % |
| `cupy_scatter_update` | 10 | 559.14us | 0.2 % |
| `cupy_copy__int64_int64` | 20 | 170.01us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 10 | 190.56us | 0.1 % |
| `cupy_scan_naive` | 30 | 63.171us | 0.1 % |
| `_ZN3cub63CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_12006detail9transform16transform_kernelINS2_10policy_hubILb0EN4cuda3std3__45tupleIJN6thrust69THRUST_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200_NS17counting_iteratorIyNSA_11use_defaultESC_SC_EENSA_17constant_iteratorIxSC_SC_EEEEEE10policy1000EiNSA_7modulusIyEENSA_10device_ptrIyEEJSD_SF_EEEvT0_iT1_T2_DpNS2_10kernel_argIT3_EE` | 20 | 78.275us | 0.0 % |
| `cupy_copy__int32_int64` | 10 | 128.25us | 0.0 % |
| `cupy_copy__int64_int32` | 10 | 120.20us | 0.0 % |
| `cupy_getitem_mask` | 10 | 100.40us | 0.0 % |
| `cupy_less__int64_int_bool` | 10 | 97.584us | 0.0 % |
| `cupy_not_equal__int64_int64_bool` | 10 | 96.358us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 10 | 90.915us | 0.0 % |
| `cupy_subtract__int32_int_int32` | 10 | 85.715us | 0.0 % |
| `void steqr_ker<stedc_params_<double2, double, int=8, int=16, int=128>, double, int=0>(__int64, double2data_type*, double2data_type*, double*, __int64, int*, int*, __int64, __int64, double2data_type, double2data_type, int*, int)` | 10 | 83.561us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 83.132us | 0.0 % |
| `_unique_update_mask_equal_nan` | 10 | 82.620us | 0.0 % |
| `cupy_copy__bool_int32` | 10 | 70.412us | 0.0 % |
| `cupy_bsum_shfl` | 20 | 23.971us | 0.0 % |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 30 | 15.079us | 0.0 % |
| `cupy_cub_any_pass1` | 10 | 39.420us | 0.0 % |
| `void sytrd4_cta<sytrd_params<double, int=16, int=32, int=32, int=32, int=0, int=1, int=2>, int=1>(int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, int)` | 10 | 34.636us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 10 | 27.225us | 0.0 % |
| `void trsm_ln_up_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 20 | 9.7880us | 0.0 % |
| `void trsm_ln_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 20 | 7.9470us | 0.0 % |
| `cupy_copy__float64_float64` | 90 | 1.3610us | 0.0 % |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 30 | 3.7590us | 0.0 % |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 30 | 3.0240us | 0.0 % |
| `void potrf_alg2_cta_upper<double, double, int=32>(int, int, double*, __int64, int*)` | 10 | 8.6400us | 0.0 % |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 10 | 7.8200us | 0.0 % |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 30 | 2.5640us | 0.0 % |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 10 | 6.4920us | 0.0 % |
| `void ormqr_cta_kernel<double, int=4, int=1>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 10 | 6.4890us | 0.0 % |
| `copy_info_kernel(int, int*)` | 60 | 998ns | 0.0 % |
| `cupy_add__float64_float64_float64` | 20 | 2.1680us | 0.0 % |
| `void scale_max<double, int=32, int=32, int=1>(__int64, __int64, double*, double*, double*, int*)` | 10 | 4.1020us | 0.0 % |
| `cupy_cub_any_pass2` | 10 | 3.7460us | 0.0 % |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 30 | 1.1940us | 0.0 % |
| `dtrsv_init(int*)` | 30 | 1.1750us | 0.0 % |
| `xxtrf4_set_info_ker(int, int*)` | 30 | 1.0990us | 0.0 % |
| `dtrsv_init_up(int*, int)` | 30 | 1.0810us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 3.2220us | 0.0 % |
| `cupy_fill` | 20 | 1.5660us | 0.0 % |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 30 | 985ns | 0.0 % |
| `void epilogue<sytrd_params<double, int=32, int=8, int=512, int=32, int=16, int=1, int=2>, int=128, int=1, int=1>(int, int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, doubledata_type*, int, int)` | 10 | 2.7160us | 0.0 % |
| `void lansy_M_stage1<double, double, int=8>(__int64, double const *, __int64, double*, int)` | 10 | 2.7070us | 0.0 % |
| `cupy_sum` | 10 | 2.6650us | 0.0 % |
| `void lansy_M_stage2<double, int=8>(__int64, double*)` | 10 | 2.4220us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 10 | 2.2810us | 0.0 % |
| `cupy_cub_all_pass1` | 10 | 2.1690us | 0.0 % |
| `cupy_cub_all_pass2` | 10 | 2.1340us | 0.0 % |
| `cupy_tril_kernel` | 10 | 1.8520us | 0.0 % |
| `cupy_copy__int64_float64` | 10 | 1.8460us | 0.0 % |
| `cupy_isfinite__float64_bool` | 10 | 1.7820us | 0.0 % |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 10 | 1.7400us | 0.0 % |
| `void scale_max<double, int=32, int=128, int=0>(__int64, __int64, double*, double*, double*, int*)` | 10 | 1.6480us | 0.0 % |
| `potrf_alg2_reset_info(int*)` | 10 | 1.6000us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 10 | 1.5870us | 0.0 % |
| `cupy_multiply__float64_float_float64` | 10 | 1.4560us | 0.0 % |
| `potrf_alg2_set_info(int, int, int*)` | 10 | 1.4170us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 10 | 1.4110us | 0.0 % |
| `xx_set_info_ker(int, int*, int)` | 10 | 1.1740us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 80 | 371.08us | 92.4 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 10 | 190.56us | 5.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 10 | 27.225us | 0.8 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 10 | 2.2810us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 83.132us | 96.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 3.2220us | 3.7 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 10 | 90.915us | 98.5 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 10 | 1.4110us | 1.5 % |
| `[CUDA memcpy HtoD]` | 20 | 6.0157ms | 3.4 % |
| `[CUDA memcpy DtoD]` | 30 | 19.842us | 0.0 % |
| `[CUDA memset]` | 160 | 1.7070us | 0.0 % |
| `[CUDA memcpy DtoH]` | 80 | 865ns | 0.0 % |
| `[CUDA memset]` | 100 | 2.2780us | 0.7 % |

Launches per call: 129.0 kernel launches (1290 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `void trsm_ln_up_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 0.062479 | 12.02% | 73.53% | 90.28% | 4.0004GB/s | 158.47MB/s |
| `cupy_copy__int32_int64` | 0.888705 | 97.74% | 100.00% | 100.00% | 30.047GB/s | 58.017GB/s |
| `void sytrd4_cta<sytrd_params<double, int=16, int=32, int=32, int=32, int=0, int=1, int=2>, int=1>(int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, int)` | 0.249628 | 15.52% | 42.86% | 30.42% | 1.6146GB/s | 37.091MB/s |
| `cupy_sum` | 0.248426 | 8.29% | 25.00% | 25.00% | 2.9707GB/s | 206.82MB/s |
| `cupy_less__int64_int_bool` | 0.871528 | 97.28% | 100.00% | 100.00% | 77.541GB/s | 12.694GB/s |
| `void scale_max<double, int=32, int=128, int=0>(__int64, __int64, double*, double*, double*, int*)` | 0.046549 | 5.61% | 75.00% | 56.25% | 4.9486GB/s | 280.05MB/s |
| `cupy_multiply__float64_float_float64` | 0.031141 | 5.11% | 100.00% | 100.00% | 3.3877GB/s | 307.70MB/s |
| `xxtrf4_set_info_ker(int, int*)` | 0.015615 | 3.15% | 0.00% | 12.50% | 5.8540GB/s | 283.24MB/s |
| `cupy_copy__int64_float64` | 0.015623 | 4.93% | 83.33% | 83.33% | 3.1161GB/s | 239.92MB/s |
| `cupy_cub_all_pass1` | 0.015621 | 6.05% | 6.25% | 3.13% | 2.1921GB/s | 149.21MB/s |
| `cupy_cub_all_pass2` | 0.015623 | 4.84% | 3.13% | 3.13% | 4.7511GB/s | 161.01MB/s |
| `cupy_copy__bool_int32` | 0.838034 | 92.90% | 100.00% | 100.00% | 16.554GB/s | 59.182GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortHistogramKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>, int, int, bool=0)` | 0.374588 | 98.01% | 100.00% | 0.00% | 39.907GB/s | 2.1130GB/s |
| `potrf_alg2_set_info(int, int, int*)` | 0.015621 | 4.93% | 0.00% | 12.50% | 6.1696GB/s | 245.95MB/s |
| `cupy_subtract__int32_int_int32` | 0.879859 | 96.90% | 100.00% | 100.00% | 45.230GB/s | 42.764GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortOnesweepKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, bool=0, __int64, __int64, __int64, int, int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64*, __int64, bool=0*, __int64* const *, __int64*, __int64* const * const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000*, __int64* const * const * const *, __int64, int, int, __int64)` | 0.240992 | 96.21% | 99.96% | 98.86% | 43.226GB/s | 42.454GB/s |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 0.017479 | 61.54% | 60.56% | 75.00% | 1.9095GB/s | 71.663MB/s |
| `cupy_cub_any_pass1` | 0.911865 | 92.62% | 25.00% | 3.13% | 27.345GB/s | 11.935GB/s |
| `sir_mats_double` | 0.031250 | 16.56% | 100.00% | 0.22% | 2.1659GB/s | 47.873MB/s |
| `cupy_cub_any_pass2` | 0.246327 | 5.79% | 23.88% | 3.13% | 1.5563GB/s | 188.22MB/s |
| `dtrsv_init(int*)` | 0.015621 | 2.86% | 0.00% | 16.67% | 4.2833GB/s | 328.18MB/s |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 0.050786 | 4.48% | 50.00% | 100.00% | 7.5287GB/s | 278.40MB/s |
| `cupy_copy__int64_int64` | 0.905226 | 97.67% | 100.00% | 100.00% | 46.082GB/s | 43.936GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int*, int*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::NullType, unsigned int, int, bool=0>(void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::scan::policy_hub<int, cuda::std::__4::plus<void>>::Policy900, int, int*, int*, int)` | 0.598387 | 93.63% | 100.77% | 99.38% | 43.250GB/s | 40.888GB/s |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 0.020818 | 53.22% | 83.33% | 100.00% | 7.0613GB/s | 279.04MB/s |
| `_unique_update_mask_equal_nan` | 0.859454 | 96.34% | 50.00% | 50.00% | 15.918GB/s | 14.588GB/s |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 0.124114 | 6.05% | 100.00% | 100.00% | 3.1827GB/s | 488.66MB/s |
| `_ZN3cub63CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_12006detail9transform16transform_kernelINS2_10policy_hubILb0EN4cuda3std3__45tupleIJN6thrust69THRUST_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200_NS17counting_iteratorIyNSA_11use_defaultESC_SC_EENSA_17constant_iteratorIxSC_SC_EEEEEE10policy1000EiNSA_7modulusIyEENSA_10device_ptrIyEEJSD_SF_EEEvT0_iT1_T2_DpNS2_10kernel_argIT3_EE` | 0.472253 | 51.51% | 0.00% | 100.00% | 2.3445GB/s | 86.435GB/s |
| `xx_set_info_ker(int, int*, int)` | 0.119731 | 3.80% | 0.00% | 12.50% | 4.1350GB/s | 259.50MB/s |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 0.020802 | 19.17% | 0.00% | 0.00% | 6.9884GB/s | 267.15MB/s |
| `cupy_isfinite__float64_bool` | 0.015620 | 6.01% | 50.00% | 25.00% | 5.3392GB/s | 256.88MB/s |
| `cupy_scatter_update` | 0.661013 | 99.38% | 100.00% | 28.14% | 28.103GB/s | 46.484GB/s |
| `cupy_bincount_kernel` | 0.839006 | 97.60% | 100.00% | 0.00% | 14.697GB/s | 1.1384GB/s |
| `potrf_alg2_reset_info(int*)` | 0.015623 | 4.49% | 12.50% | 12.50% | 4.0891GB/s | 237.86MB/s |
| `cupy_add__float64_float64_float64` | 0.031151 | 6.11% | 100.00% | 100.00% | 3.3432GB/s | 251.67MB/s |
| `void steqr_ker<stedc_params_<double2, double, int=8, int=16, int=128>, double, int=0>(__int64, double2data_type*, double2data_type*, double*, __int64, int*, int*, __int64, __int64, double2data_type, double2data_type, int*, int)` | 0.015625 | 16.02% | 93.75% | 98.81% | 1.8518GB/s | 17.020MB/s |
| `void trsm_ln_kernel<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, int, double const *, int, double*, int, double, double const *, int, int*)` | 0.062475 | 12.47% | 88.46% | 90.28% | 2.9403GB/s | 133.82MB/s |
| `sir_slice_mean_double` | 0.024532 | 29.08% | 47.50% | 0.16% | 2.2413GB/s | 50.641MB/s |
| `void potrf_alg2_cta_upper<double, double, int=32>(int, int, double*, __int64, int*)` | 0.497181 | 12.97% | 25.00% | 25.00% | 2.9535GB/s | 90.344MB/s |
| `cupy_copy__int64_int32` | 0.884012 | 96.47% | 50.00% | 100.00% | 61.333GB/s | 29.818GB/s |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 0.044354 | 12.52% | 55.00% | 70.83% | 4.3195GB/s | 98.474MB/s |
| `cupy_getitem_mask` | 0.856875 | 96.79% | 99.95% | 25.00% | 13.169GB/s | 4.9307GB/s |
| `cupy_fill` | 0.015621 | 3.94% | 0.00% | 14.06% | 4.9390GB/s | 278.22MB/s |
| `cupy_scan_naive` | 0.468634 | 42.85% | 63.89% | 83.23% | 8.6945GB/s | 26.584GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceScanInitKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::ScanTileState<int, bool=1>>(int, int)` | 0.061939 | 14.69% | 0.00% | 99.46% | 10.923GB/s | 1.1719GB/s |
| `cupy_multiply__float_float64_float64` | 0.031159 | 4.22% | 100.00% | 100.00% | 5.9538GB/s | 374.66MB/s |
| `cupy_take` | 0.456520 | 52.73% | 59.94% | 98.38% | 76.213GB/s | 18.149GB/s |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 0.015624 | 8.97% | 50.00% | 50.00% | 5.3040GB/s | 266.52MB/s |
| `sir_colmean_double` | 0.166687 | 99.63% | 25.00% | 25.00% | 50.099GB/s | 342.57MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortExclusiveSumKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<__int64, __int64, __int64>::Policy1000, __int64>(__int64*)` | 0.165321 | 39.26% | 100.00% | 100.00% | 11.727GB/s | 1.4875GB/s |
| `cupy_tril_kernel` | 0.031158 | 6.38% | 75.00% | 100.00% | 5.0631GB/s | 253.56MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 0.123591 | 8.15% | 100.00% | 25.00% | 4.8833GB/s | 189.97MB/s |
| `void lansy_M_stage1<double, double, int=8>(__int64, double const *, __int64, double*, int)` | 0.164697 | 48.96% | 75.00% | 25.00% | 1.5720GB/s | 157.52MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 0.711382 | 96.83% | 50.01% | 25.00% | 86.047GB/s | 4.7542GB/s |
| `copy_info_kernel(int, int*)` | 0.015618 | 3.16% | 0.00% | 12.50% | 3.0384GB/s | 241.72MB/s |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 0.124768 | 10.13% | 50.00% | 0.00% | 3.3080GB/s | 125.68MB/s |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 0.045662 | 11.36% | 75.00% | 70.83% | 3.4308GB/s | 75.835MB/s |
| `void scale_max<double, int=32, int=32, int=1>(__int64, __int64, double*, double*, double*, int*)` | 0.015626 | 10.06% | 93.75% | 80.00% | 4.9917GB/s | 101.82MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>(__int64 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000 const *, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceRadixSortSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::radix::policy_hub<double, __int64, __int64>::Policy1000, bool=0, double, __int64, __int64, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::identity_decomposer_t>**, bool=0, int, int, double)` | 0.124955 | 15.21% | 25.00% | 100.00% | 2.5817GB/s | 29.452MB/s |
| `cupy_bsum_shfl` | 0.450722 | 59.38% | 49.92% | 12.50% | 23.531GB/s | 9.4336GB/s |
| `void ormqr_cta_kernel<double, int=4, int=1>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 0.124444 | 12.21% | 87.50% | 87.50% | 1.9278GB/s | 103.30MB/s |
| `cupy_not_equal__int64_int64_bool` | 0.875485 | 95.68% | 94.12% | 100.00% | 77.610GB/s | 12.653GB/s |
| `void epilogue<sytrd_params<double, int=32, int=8, int=512, int=32, int=16, int=1, int=2>, int=128, int=1, int=1>(int, int, doubledata_type*, int, int, doublepod_type*, int, doublepod_type*, int, doubledata_type*, int, doubledata_type*, int, int)` | 0.040586 | 8.04% | 51.14% | 50.00% | 4.2324GB/s | 390.49MB/s |
| `cupy_copy__float64_float64` | 0.027726 | 5.68% | 100.00% | 66.67% | 4.5066GB/s | 456.64MB/s |
| `dtrsv_init_up(int*, int)` | 0.015617 | 3.02% | 0.00% | 16.67% | 5.4145GB/s | 300.23MB/s |
| `void lansy_M_stage2<double, int=8>(__int64, double*)` | 0.123082 | 7.70% | 100.00% | 25.00% | 2.5898GB/s | 100.48MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
