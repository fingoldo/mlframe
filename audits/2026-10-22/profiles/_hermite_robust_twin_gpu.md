# `_hermite_robust_twin_gpu` (GPU twin of ``_hermite_robust._huber_irls_lstsq``: the Huber IRLS loop with every row-wise pass and every order statistic on the device.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `huber_irls_backend` (400000 rows)

Device 106.40 ms per call (call returns after the result copy to the host), host kernel 345.42 ms per call; host / device = 3.25.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       36    0.232    0.006    0.232    0.006 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       32    0.076    0.002    0.077    0.002 D:\Temp\wt2\src\mlframe\feature_selection\filters\hermite_fe\_hermite_robust_twin_gpu.py:213(_sort_on_device)
        4    0.069    0.017    0.069    0.017 {built-in method cupy_backends.cuda.libs.cusolver.dgesvd}
        4    0.023    0.006    0.432    0.108 D:\Temp\wt2\src\mlframe\feature_selection\filters\hermite_fe\_hermite_robust_twin_gpu.py:232(huber_irls_lstsq_dev)
       20    0.009    0.000    0.009    0.000 {built-in method cupy._core.core.array}
        4    0.009    0.002    0.081    0.020 D:\ProgramData\anaconda3\Lib\site-packages\cupy\linalg\_solve.py:131(lstsq)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `huber_sort_local` | 1520 | 231.76us | 34.4 % |
| `huber_sort_pass` | 4400 | 64.975us | 27.9 % |
| `huber_normal_double` | 40 | 3.3711ms | 13.2 % |
| `void geqr2_gmem_domino<double, double, int=9>(int, int, double*, int, double*, int*, int*)` | 10 | 5.0919ms | 5.0 % |
| `void gemv2T_kernel_val<int, int, double, double, double, double, int=128, int=16, int=2, int=2, bool=0, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int, double, double)` | 20 | 2.1588ms | 4.2 % |
| `void dgemm_largek<bool=1, bool=0, int=4, int=4, int=4, int=3, int=3, int=18>(double*, double const *, double const *, int, int, int, int, int, int, double const *, double const *, double, double, int, int, int*, int*)` | 10 | 3.5928ms | 3.5 % |
| `void gemmSN_NN_kernel<double, int=128, int=2, int=4, int=8, int=3, int=4, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 50 | 578.60us | 2.8 % |
| `huber_resid_double` | 40 | 299.89us | 1.2 % |
| `cupy_copy__float64_float64` | 90 | 119.31us | 1.1 % |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 60 | 139.41us | 0.8 % |
| `huber_sort_fill_double` | 80 | 79.829us | 0.6 % |
| `void larft_vtv_32<double, int=128>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64)` | 20 | 226.63us | 0.4 % |
| `void batch_eye_kernel<double, int=5, int=3>(__int64, __int64, double*, __int64, __int64, int)` | 30 | 88.990us | 0.3 % |
| `void dot_kernel<double, int=128, int=0, cublasDotParams<cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>>(double const )` | 10 | 260.29us | 0.2 % |
| `void orgqr_step1_kernel<double, int=5, int=3>(int, int, int, double*, int)` | 20 | 73.348us | 0.1 % |
| `cupy_subtract__float64_float64_float64` | 10 | 96.313us | 0.1 % |
| `cupy_square__float64_float64` | 10 | 66.111us | 0.1 % |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 40 | 12.025us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 42.025us | 0.0 % |
| `void larfg_kernel_fast<double, double, int=6>(__int64, double*, __int64, double*, __int64, __int64, double*, __int64)` | 90 | 4.6310us | 0.0 % |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 40 | 7.6060us | 0.0 % |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 40 | 6.3830us | 0.0 % |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 40 | 4.6800us | 0.0 % |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_RVF_kernel_v3<double, double, int=16, int=32>(int, int, double const *, double const , double*, int)` | 70 | 2.6180us | 0.0 % |
| `void ger_kernel<double, double, int=256, int=5, bool=0>(cublasGerParams<double, double>)` | 100 | 1.6310us | 0.0 % |
| `huber_pick` | 80 | 2.0150us | 0.0 % |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 40 | 3.9640us | 0.0 % |
| `void cuds_gemv_t_kernel<double, int=8, int=1>(int, int, double const *, __int64, double const *, int, double const *, double const *, double, double, int, double*, int, int)` | 50 | 2.7440us | 0.0 % |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_LVF_kernel_v2<double, double, int=8, int=32>(int, int, double const *, double const , double*, int)` | 70 | 1.9420us | 0.0 % |
| `huber_check` | 40 | 3.0430us | 0.0 % |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 40 | 3.0030us | 0.0 % |
| `void larf_minus_tau<double>(double const *, double*)` | 100 | 1.1290us | 0.0 % |
| `void larft_T_32<double, int=256>(int, double*, int, __int64, double const *, __int64)` | 20 | 5.2940us | 0.0 % |
| `huber_zero` | 80 | 1.2130us | 0.0 % |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=1, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 30 | 2.9450us | 0.0 % |
| `void gebd2_set_D<double, double>(__int64, __int64, double*, double*, double const *, double*)` | 60 | 1.2450us | 0.0 % |
| `void gebd2_set_AII<double, double>(double*, double const *)` | 60 | 1.1280us | 0.0 % |
| `void gemmSN_TN_kernel<double, int=128, int=16, int=2, int=4, int=6, int=7, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 10 | 6.5600us | 0.0 % |
| `copy_info_kernel(int, int*)` | 50 | 1.1800us | 0.0 % |
| `void gebd2_set_AIIP1<double, double>(double*, double const *)` | 50 | 1.1140us | 0.0 % |
| `void gebd2_set_E<double, double>(__int64, double*, double*)` | 50 | 1.1090us | 0.0 % |
| `void ormqr_cta_kernel<double, int=4, int=0>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 10 | 5.2510us | 0.0 % |
| `void rot_kernel_val<double, double, double, double>(cublasRotParamsVal<double, double, double>)` | 20 | 2.5020us | 0.0 % |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 40 | 1.2150us | 0.0 % |
| `xxtrf4_set_info_ker(int, int*)` | 40 | 1.1370us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, double*, unsigned int, nan_handling_max<double>, double, double, cuda::std::__4::__identity>(unsigned int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, unsigned int)` | 10 | 4.5340us | 0.0 % |
| `cupy_cub_all_pass1` | 20 | 2.2640us | 0.0 % |
| `dtrsv_init_up(int*, int)` | 40 | 1.1260us | 0.0 % |
| `dtrsv_init(int*)` | 40 | 1.1200us | 0.0 % |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 40 | 1.0700us | 0.0 % |
| `cupy_cub_all_pass2` | 20 | 2.0830us | 0.0 % |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=2, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 10 | 3.9800us | 0.0 % |
| `cupy_isfinite__float64_bool` | 20 | 1.8830us | 0.0 % |
| `void reduce_1Block_kernel<double, int=128, int=7, cublasGemvTensorStridedBatched<double>, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(double const *, double, double, int, double const *, double, cublasGemvTensorStridedBatched<double>, double const , cublasPointerMode_t, cublasLtEpilogue_t, cublasGemvTensorStridedBatched<biasType<double const value_type, double>::type const >)` | 10 | 3.7280us | 0.0 % |
| `void scal_kernel_val<double, double>(cublasScalParamsVal<double, double>)` | 20 | 1.8200us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.2500us | 0.0 % |
| `void transpose_readWrite_alignment_kernel<double, double, int=1, bool=1, int=6, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 10 | 2.6650us | 0.0 % |
| `cupy_true_divide__float_float64_float64` | 10 | 2.3330us | 0.0 % |
| `cupy_scan_naive` | 10 | 2.1950us | 0.0 % |
| `cupy_cub_sum_with_dtype_pass2` | 10 | 2.0600us | 0.0 % |
| `cupy_cub_sum_with_dtype_pass1` | 10 | 2.0380us | 0.0 % |
| `void gemmk1_kernel<int, double, int=256, int=5, bool=0, bool=0, bool=1, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double, int=0>(cublasGemmk1Params<double, double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double, biasType<cublasGemvTensorStridedBatched<double const >::value_type, double>::type>)` | 10 | 2.0320us | 0.0 % |
| `void larfg_set_tau_zero<double>(double*, __int64, int)` | 20 | 1.0080us | 0.0 % |
| `void geqrf_copy_R_kernel<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 10 | 1.8550us | 0.0 % |
| `cupy_less_equal__float64_float64_bool` | 10 | 1.7080us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 10 | 1.6670us | 0.0 % |
| `void shift_householder_vector_byRow<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 10 | 1.5930us | 0.0 % |
| `cupy_subtract__int32_int32_int32` | 10 | 1.5070us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 10 | 1.5070us | 0.0 % |
| `cupy_not_equal__int32_int_bool` | 10 | 1.4330us | 0.0 % |
| `void scal_kernel<double, double, int=1, bool=1, int=6, int=4, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 10 | 1.4330us | 0.0 % |
| `cupy_fill` | 10 | 1.2000us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, double*, unsigned int, nan_handling_max<double>, double, double, cuda::std::__4::__identity>(unsigned int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, unsigned int)` | 10 | 4.5340us | 100.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 42.025us | 92.8 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.2500us | 7.2 % |
| `[CUDA memcpy HtoD]` | 330 | 110.26us | 3.5 % |
| `[CUDA memcpy DtoH]` | 150 | 851ns | 0.0 % |
| `[CUDA memset]` | 90 | 899ns | 0.0 % |

Launches per call: 823.0 kernel launches (8230 over 10 calls; the copies are listed above).
