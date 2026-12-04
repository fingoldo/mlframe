# `_hermite_robust_twin_gpu` (GPU twin of ``_hermite_robust._huber_irls_lstsq``: the Huber IRLS loop with every row-wise pass and every order statistic on the device.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `huber_irls_backend` (400000 rows)

Device 59.76 ms per call (call returns after the result copy to the host), host kernel 100.72 ms per call; host / device = 1.69.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.082    0.020    0.082    0.020 {built-in method cupy_backends.cuda.libs.cusolver.dgesvd}
       36    0.061    0.002    0.061    0.002 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       32    0.029    0.001    0.029    0.001 D:\Temp\wt2\src\mlframe\feature_selection\filters\hermite_fe\_hermite_robust_twin_gpu.py:324(_radix_median)
        4    0.020    0.005    0.228    0.057 D:\Temp\wt2\src\mlframe\feature_selection\filters\hermite_fe\_hermite_robust_twin_gpu.py:348(huber_irls_lstsq_dev)
       20    0.011    0.001    0.011    0.001 {built-in method cupy._core.core.array}
        4    0.006    0.002    0.093    0.023 D:\ProgramData\anaconda3\Lib\site-packages\cupy\linalg\_solve.py:131(lstsq)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `huber_normal_double` | 50 | 3.3553ms | 34.2 % |
| `void geqr2_gmem_domino<double, double, int=9>(int, int, double*, int, double*, int*, int*)` | 10 | 5.1410ms | 10.5 % |
| `huber_rs_hist` | 1280 | 35.584us | 9.3 % |
| `void gemv2T_kernel_val<int, int, double, double, double, double, int=128, int=16, int=2, int=2, bool=0, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int, double, double)` | 20 | 2.1791ms | 8.9 % |
| `void dgemm_largek<bool=1, bool=0, int=4, int=4, int=4, int=3, int=3, int=18>(double*, double const *, double const *, int, int, int, int, int, int, double const *, double const *, double, double, int, int, int*, int*)` | 10 | 3.5663ms | 7.3 % |
| `void gemmSN_NN_kernel<double, int=128, int=2, int=4, int=8, int=3, int=4, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 50 | 582.31us | 5.9 % |
| `huber_rs_step` | 1280 | 21.292us | 5.5 % |
| `huber_resid_double` | 40 | 294.18us | 2.4 % |
| `cupy_copy__float64_float64` | 90 | 110.42us | 2.0 % |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 60 | 133.49us | 1.6 % |
| `huber_rs_fill_double` | 80 | 61.888us | 1.0 % |
| `void larft_vtv_32<double, int=128>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64)` | 20 | 224.20us | 0.9 % |
| `void batch_eye_kernel<double, int=5, int=3>(__int64, __int64, double*, __int64, __int64, int)` | 30 | 87.752us | 0.5 % |
| `void dot_kernel<double, int=128, int=0, cublasDotParams<cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>>(double const )` | 10 | 260.01us | 0.5 % |
| `void orgqr_step1_kernel<double, int=5, int=3>(int, int, int, double*, int)` | 20 | 72.732us | 0.3 % |
| `cupy_subtract__float64_float64_float64` | 10 | 94.310us | 0.2 % |
| `cupy_square__float64_float64` | 10 | 65.708us | 0.1 % |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 40 | 11.955us | 0.1 % |
| `void larfg_kernel_fast<double, double, int=6>(__int64, double*, __int64, double*, __int64, __int64, double*, __int64)` | 90 | 4.5800us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 40.611us | 0.1 % |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 40 | 7.3850us | 0.1 % |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 40 | 5.8360us | 0.1 % |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 40 | 4.7800us | 0.0 % |
| `huber_rs_store` | 160 | 1.1830us | 0.0 % |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_RVF_kernel_v3<double, double, int=16, int=32>(int, int, double const *, double const , double*, int)` | 70 | 2.6350us | 0.0 % |
| `huber_rs_init` | 160 | 1.1010us | 0.0 % |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 40 | 4.2150us | 0.0 % |
| `void ger_kernel<double, double, int=256, int=5, bool=0>(cublasGerParams<double, double>)` | 100 | 1.6180us | 0.0 % |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_LVF_kernel_v2<double, double, int=8, int=32>(int, int, double const *, double const , double*, int)` | 70 | 2.0000us | 0.0 % |
| `huber_rs_pick` | 80 | 1.6940us | 0.0 % |
| `void cuds_gemv_t_kernel<double, int=8, int=1>(int, int, double const *, __int64, double const *, int, double const *, double const *, double, double, int, double*, int, int)` | 50 | 2.6660us | 0.0 % |
| `huber_zero` | 90 | 1.4800us | 0.0 % |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 40 | 3.1110us | 0.0 % |
| `huber_check` | 40 | 3.0150us | 0.0 % |
| `void larf_minus_tau<double>(double const *, double*)` | 100 | 1.1260us | 0.0 % |
| `void larft_T_32<double, int=256>(int, double*, int, __int64, double const *, __int64)` | 20 | 5.0440us | 0.0 % |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=1, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 30 | 2.8670us | 0.0 % |
| `void gebd2_set_D<double, double>(__int64, __int64, double*, double*, double const *, double*)` | 60 | 1.2770us | 0.0 % |
| `copy_info_kernel(int, int*)` | 50 | 1.4600us | 0.0 % |
| `void gemmSN_TN_kernel<double, int=128, int=16, int=2, int=4, int=6, int=7, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 10 | 6.7320us | 0.0 % |
| `void gebd2_set_AII<double, double>(double*, double const *)` | 60 | 1.1210us | 0.0 % |
| `void gebd2_set_AIIP1<double, double>(double*, double const *)` | 50 | 1.1180us | 0.0 % |
| `void gebd2_set_E<double, double>(__int64, double*, double*)` | 50 | 1.0910us | 0.0 % |
| `void ormqr_cta_kernel<double, int=4, int=0>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 10 | 5.3720us | 0.0 % |
| `void rot_kernel_val<double, double, double, double>(cublasRotParamsVal<double, double, double>)` | 20 | 2.5180us | 0.0 % |
| `dtrsv_init_up(int*, int)` | 40 | 1.2310us | 0.0 % |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 40 | 1.1990us | 0.0 % |
| `xxtrf4_set_info_ker(int, int*)` | 40 | 1.1450us | 0.0 % |
| `dtrsv_init(int*)` | 40 | 1.1330us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, double*, unsigned int, nan_handling_max<double>, double, double, cuda::std::__4::__identity>(unsigned int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, unsigned int)` | 10 | 4.3100us | 0.0 % |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 40 | 1.0650us | 0.0 % |
| `cupy_cub_all_pass1` | 20 | 2.1260us | 0.0 % |
| `cupy_cub_all_pass2` | 20 | 2.0720us | 0.0 % |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=2, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 10 | 3.9320us | 0.0 % |
| `void reduce_1Block_kernel<double, int=128, int=7, cublasGemvTensorStridedBatched<double>, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(double const *, double, double, int, double const *, double, cublasGemvTensorStridedBatched<double>, double const , cublasPointerMode_t, cublasLtEpilogue_t, cublasGemvTensorStridedBatched<biasType<double const value_type, double>::type const >)` | 10 | 3.6800us | 0.0 % |
| `void scal_kernel_val<double, double>(cublasScalParamsVal<double, double>)` | 20 | 1.8170us | 0.0 % |
| `cupy_isfinite__float64_bool` | 20 | 1.6680us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.2030us | 0.0 % |
| `void transpose_readWrite_alignment_kernel<double, double, int=1, bool=1, int=6, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 10 | 2.5820us | 0.0 % |
| `cupy_true_divide__float_float64_float64` | 10 | 2.3580us | 0.0 % |
| `cupy_cub_sum_with_dtype_pass1` | 10 | 2.1950us | 0.0 % |
| `void gemmk1_kernel<int, double, int=256, int=5, bool=0, bool=0, bool=1, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double, int=0>(cublasGemmk1Params<double, double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double, biasType<cublasGemvTensorStridedBatched<double const >::value_type, double>::type>)` | 10 | 2.0440us | 0.0 % |
| `cupy_cub_sum_with_dtype_pass2` | 10 | 2.0410us | 0.0 % |
| `cupy_scan_naive` | 10 | 2.0410us | 0.0 % |
| `void larfg_set_tau_zero<double>(double*, __int64, int)` | 20 | 995ns | 0.0 % |
| `void geqrf_copy_R_kernel<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 10 | 1.8590us | 0.0 % |
| `void shift_householder_vector_byRow<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 10 | 1.7180us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 10 | 1.6950us | 0.0 % |
| `cupy_less_equal__float64_float64_bool` | 10 | 1.6700us | 0.0 % |
| `cupy_not_equal__int32_int_bool` | 10 | 1.5960us | 0.0 % |
| `cupy_subtract__int32_int32_int32` | 10 | 1.4680us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 10 | 1.4680us | 0.0 % |
| `void scal_kernel<double, double, int=1, bool=1, int=6, int=4, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 10 | 1.4110us | 0.0 % |
| `cupy_fill` | 10 | 1.2220us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, double*, unsigned int, nan_handling_max<double>, double, double, cuda::std::__4::__identity>(unsigned int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, unsigned int)` | 10 | 4.3100us | 100.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 40.611us | 92.7 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.2030us | 7.3 % |
| `[CUDA memcpy HtoD]` | 330 | 113.23us | 7.6 % |
| `[CUDA memcpy DtoH]` | 150 | 864ns | 0.0 % |
| `[CUDA memset]` | 110 | 1.1000us | 0.0 % |

Launches per call: 521.0 kernel launches (5210 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `huber_rs_pick` | 0.015623 | 4.30% | 25.00% | 25.00% | 470.66MB/s | 125.82MB/s |
| `huber_rs_hist` | 0.965512 | 91.00% | 98.76% | 0.00% | 78.863GB/s | 10.860GB/s |
| `void dgemm_largek<bool=1, bool=0, int=4, int=4, int=4, int=3, int=3, int=18>(double*, double const *, double const *, int, int, int, int, int, int, double const *, double const *, double, double, int, int, int*, int*)` | 0.414206 | 98.67% | 97.03% | 20.84% | 10.184GB/s | 448.85MB/s |
| `void batch_eye_kernel<double, int=5, int=3>(__int64, __int64, double*, __int64, __int64, int)` | 0.330155 | 36.53% | 0.00% | 79.17% | 33.768MB/s | 83.812GB/s |
| `cupy_multiply__float64_float64_float64` | 0.015618 | 5.17% | 75.00% | 75.00% | 0.9892GB/s | 514.52MB/s |
| `void geqrf_copy_R_kernel<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 0.109538 | 6.24% | 65.63% | 75.00% | 994.80MB/s | 1.2086GB/s |
| `huber_normal_double` | 0.965364 | 98.67% | 25.88% | 0.00% | 7.4075GB/s | 463.41MB/s |
| `huber_rs_fill_double` | 0.850940 | 95.51% | 95.83% | 100.00% | 44.532GB/s | 43.610GB/s |
| `void gebd2_set_AII<double, double>(double*, double const *)` | 0.015621 | 4.54% | 25.00% | 25.00% | 743.57MB/s | 340.95MB/s |
| `void transpose_readWrite_alignment_kernel<double, double, int=1, bool=1, int=6, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 0.124591 | 7.93% | 62.50% | 65.79% | 1.3902GB/s | 894.93MB/s |
| `xxtrf4_set_info_ker(int, int*)` | 0.015617 | 3.10% | 0.00% | 12.50% | 720.94MB/s | 252.14MB/s |
| `cupy_cub_all_pass1` | 0.015621 | 3.96% | 4.69% | 3.13% | 230.94MB/s | 90.028MB/s |
| `void gebd2_set_E<double, double>(__int64, double*, double*)` | 0.015621 | 4.42% | 25.00% | 25.00% | 872.35MB/s | 337.30MB/s |
| `cupy_cub_all_pass2` | 0.015623 | 6.02% | 3.13% | 3.13% | 879.14MB/s | 145.63MB/s |
| `huber_resid_double` | 0.950284 | 98.53% | 27.91% | 100.00% | 71.286GB/s | 11.147GB/s |
| `void scal_kernel<double, double, int=1, bool=1, int=6, int=4, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 0.123371 | 4.69% | 0.00% | 82.50% | 956.02MB/s | 843.54MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 0.122632 | 8.86% | 100.00% | 25.00% | 2.2328GB/s | 1.2427GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, double*, unsigned int, nan_handling_max<double>, double, double, cuda::std::__4::__identity>(unsigned int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, unsigned int)` | 0.101132 | 8.48% | 75.00% | 25.00% | 1.0683GB/s | 67.318MB/s |
| `cupy_subtract__float64_float64_float64` | 0.912929 | 95.85% | 100.00% | 100.00% | 60.419GB/s | 29.878GB/s |
| `void getrf_pivot<getrf_params_<double, int=32, int=1, int=32, int=32, int=1>>(int, int, int, void*, int, __int64*, int, doubledata_type*, unsigned int*, unsigned int*, doubledata_type*, unsigned int, unsigned int, unsigned int, int*)` | 0.015624 | 47.99% | 49.25% | 58.33% | 267.43MB/s | 92.941MB/s |
| `void orgqr_step1_kernel<double, int=5, int=3>(int, int, int, double*, int)` | 0.322035 | 50.11% | 0.00% | 61.98% | 62.971MB/s | 23.901MB/s |
| `dtrsv_init(int*)` | 0.015623 | 3.25% | 0.00% | 12.50% | 641.47MB/s | 237.83MB/s |
| `void gemmSN_NN_kernel<double, int=128, int=2, int=4, int=8, int=3, int=4, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 0.183492 | 51.31% | 75.90% | 84.09% | 32.202GB/s | 13.212GB/s |
| `void ipiv_64_to_32_ker<int=128>(__int64, __int64 const *, int*)` | 0.048237 | 4.27% | 37.50% | 75.00% | 806.23MB/s | 233.09MB/s |
| `huber_rs_store` | 0.015621 | 3.49% | 25.00% | 25.00% | 503.54MB/s | 146.46MB/s |
| `void dot_kernel<double, int=128, int=0, cublasDotParams<cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>>(double const )` | 0.858750 | 93.58% | 100.00% | 25.00% | 92.254GB/s | 1.4094GB/s |
| `void ipiv_lower_small<double, int=32>(int, void*, int, __int64*, int, int)` | 0.015623 | 50.76% | 58.33% | 75.00% | 676.86MB/s | 108.34MB/s |
| `void larft_vtv_32<double, int=128>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64)` | 0.201485 | 57.72% | 87.50% | 25.00% | 59.558GB/s | 925.09MB/s |
| `cupy_less_equal__float64_float64_bool` | 0.015618 | 4.20% | 58.33% | 18.75% | 993.21MB/s | 528.14MB/s |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 0.330121 | 37.08% | 77.78% | 77.78% | 44.572GB/s | 44.459GB/s |
| `void cuds_gemv_t_kernel<double, int=8, int=1>(int, int, double const *, __int64, double const *, int, double const *, double const *, double, double, int, double*, int, int)` | 0.119536 | 26.70% | 61.50% | 25.00% | 1.1396GB/s | 363.99MB/s |
| `cupy_isfinite__float64_bool` | 0.015624 | 4.01% | 37.50% | 18.75% | 411.33MB/s | 194.36MB/s |
| `void ipiv_lower_diag<double, int=32>(int, void*, int, int*, int)` | 0.015617 | 17.82% | 0.00% | 0.00% | 551.97MB/s | 199.85MB/s |
| `void gebd2_set_D<double, double>(__int64, __int64, double*, double*, double const *, double*)` | 0.015622 | 4.89% | 25.00% | 25.00% | 686.19MB/s | 309.42MB/s |
| `void ormqr_cta_kernel<double, int=4, int=0>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 0.124001 | 10.48% | 68.75% | 62.50% | 306.28MB/s | 42.539MB/s |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_LVF_kernel_v2<double, double, int=8, int=32>(int, int, double const *, double const , double*, int)` | 0.088146 | 7.32% | 60.71% | 25.00% | 893.39MB/s | 176.90MB/s |
| `huber_rs_step` | 0.015625 | 13.77% | 12.91% | 12.60% | 128.75MB/s | 32.062MB/s |
| `void reduce_1Block_kernel<double, int=128, int=7, cublasGemvTensorStridedBatched<double>, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(double const *, double, double, int, double const *, double, cublasGemvTensorStridedBatched<double>, double const , cublasPointerMode_t, cublasLtEpilogue_t, cublasGemvTensorStridedBatched<biasType<double const value_type, double>::type const >)` | 0.053795 | 55.55% | 100.00% | 25.00% | 1.8984GB/s | 203.70MB/s |
| `cupy_not_equal__int32_int_bool` | 0.015627 | 3.95% | 12.50% | 3.13% | 836.33MB/s | 682.72MB/s |
| `void gemmSN_TN_kernel<double, int=128, int=16, int=2, int=4, int=6, int=7, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 0.062453 | 10.50% | 85.71% | 50.00% | 1.3135GB/s | 136.45MB/s |
| `cupy_subtract__int32_int32_int32` | 0.015623 | 4.27% | 12.50% | 12.50% | 558.13MB/s | 87.359MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 0.860432 | 93.02% | 50.04% | 25.00% | 71.861GB/s | 10.537GB/s |
| `void larfg_set_tau_zero<double>(double*, __int64, int)` | 0.119180 | 3.45% | 0.00% | 25.00% | 559.30MB/s | 132.53MB/s |
| `void scal_kernel_val<double, double>(cublasScalParamsVal<double, double>)` | 0.085560 | 5.80% | 25.00% | 25.00% | 977.00MB/s | 116.31MB/s |
| `void larf_minus_tau<double>(double const *, double*)` | 0.015621 | 4.64% | 25.00% | 25.00% | 722.20MB/s | 374.83MB/s |
| `void trsv_ln_exec_up<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=0>(int, double const *, __int64, double*, __int64, int*)` | 0.042999 | 11.68% | 45.00% | 54.17% | 920.56MB/s | 60.931MB/s |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=1, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 0.062437 | 9.19% | 43.45% | 45.83% | 1.7523GB/s | 294.45MB/s |
| `cupy_fill` | 0.015615 | 3.68% | 0.00% | 12.50% | 757.11MB/s | 417.38MB/s |
| `cupy_scan_naive` | 0.248020 | 5.77% | 18.75% | 75.00% | 958.51MB/s | 445.37MB/s |
| `cupy_multiply__float_float64_float64` | 0.015615 | 2.21% | 25.00% | 25.00% | 0.9770GB/s | 422.95MB/s |
| `void geqr2_gmem_domino<double, double, int=9>(int, int, double*, int, double*, int*, int*)` | 0.249997 | 55.42% | 92.07% | 92.22% | 33.540GB/s | 12.295GB/s |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_RVF_kernel_v3<double, double, int=16, int=32>(int, int, double const *, double const , double*, int)` | 0.015624 | 10.03% | 72.54% | 75.00% | 1.6496GB/s | 684.12MB/s |
| `cupy_cub_sum_with_dtype_pass1` | 0.015621 | 6.58% | 4.69% | 12.50% | 953.67MB/s | 397.94MB/s |
| `void create_pivot_v2<int=32>(int, int*, __int64*, int)` | 0.015623 | 8.04% | 37.50% | 50.00% | 1.0824GB/s | 508.95MB/s |
| `void gebd2_set_AIIP1<double, double>(double*, double const *)` | 0.015621 | 4.14% | 25.00% | 25.00% | 871.91MB/s | 266.99MB/s |
| `cupy_cub_sum_with_dtype_pass2` | 0.015621 | 3.99% | 12.50% | 12.50% | 614.45MB/s | 146.85MB/s |
| `cupy_square__float64_float64` | 0.869464 | 95.87% | 100.00% | 100.00% | 43.916GB/s | 42.846GB/s |
| `void shift_householder_vector_byRow<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 0.112643 | 5.55% | 50.00% | 75.00% | 1.3338GB/s | 307.11MB/s |
| `void gemv2T_kernel_val<int, int, double, double, double, double, int=128, int=16, int=2, int=2, bool=0, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int, double, double)` | 0.274191 | 53.02% | 95.94% | 46.48% | 4.8063GB/s | 1.2021GB/s |
| `void gemmk1_kernel<int, double, int=256, int=5, bool=0, bool=0, bool=1, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double, int=0>(cublasGemmk1Params<double, double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double, biasType<cublasGemvTensorStridedBatched<double const >::value_type, double>::type>)` | 0.124653 | 5.06% | 25.00% | 25.00% | 1.2164GB/s | 224.62MB/s |
| `copy_info_kernel(int, int*)` | 0.015619 | 2.75% | 0.00% | 12.50% | 556.58MB/s | 133.79MB/s |
| `void rot_kernel_val<double, double, double, double>(cublasRotParamsVal<double, double, double>)` | 0.102609 | 7.42% | 50.00% | 50.00% | 1.2285GB/s | 374.49MB/s |
| `huber_zero` | 0.024276 | 3.54% | 0.00% | 64.14% | 749.79MB/s | 175.07MB/s |
| `void larft_T_32<double, int=256>(int, double*, int, __int64, double const *, __int64)` | 0.124090 | 8.89% | 58.33% | 66.76% | 1.1830GB/s | 382.05MB/s |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=2, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 0.062445 | 10.44% | 50.00% | 62.50% | 1.6491GB/s | 544.32MB/s |
| `void laswp_kernel2<double, bool=0, int>(int, double*, __int64, int, int, int const *, int)` | 0.124727 | 8.67% | 31.25% | 25.00% | 982.90MB/s | 123.01MB/s |
| `void trsv_ln_exec<double, unsigned int=32, unsigned int=32, unsigned int=4, bool=1>(int, double const *, __int64, double*, __int64, int*)` | 0.046498 | 10.29% | 58.33% | 54.17% | 1.1543GB/s | 260.24MB/s |
| `huber_check` | 0.015622 | 7.19% | 25.00% | 25.00% | 842.44MB/s | 110.80MB/s |
| `cupy_true_divide__float_float64_float64` | 0.015620 | 6.14% | 75.00% | 75.00% | 889.97MB/s | 148.98MB/s |
| `void larfg_kernel_fast<double, double, int=6>(__int64, double*, __int64, double*, __int64, __int64, double*, __int64)` | 0.031038 | 10.95% | 31.48% | 29.40% | 998.15MB/s | 241.30MB/s |
| `void ger_kernel<double, double, int=256, int=5, bool=0>(cublasGerParams<double, double>)` | 0.122821 | 6.52% | 35.21% | 47.29% | 1.0724GB/s | 354.36MB/s |
| `huber_rs_init` | 0.118731 | 2.90% | 0.00% | 95.59% | 497.96MB/s | 165.23MB/s |
| `cupy_copy__float64_float64` | 0.116153 | 15.22% | 80.56% | 59.14% | 73.116GB/s | 18.947GB/s |
| `dtrsv_init_up(int*, int)` | 0.015619 | 3.00% | 0.00% | 12.50% | 503.72MB/s | 216.07MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Tiled normal-equation kernel (2026-12-04)

`huber_normal_tiled` replaces the one-row-per-thread `huber_normal` as the default (the earlier kernel stays behind `normal="rows"`). A block stages a 128-row tile in shared memory with coalesced loads of the row-major design, each thread owns one (entry, row subset) pair and one atomicAdd per entry closes the block. 1M rows x 6 columns, nvprof, 4 calls:

| Kernel | Time per call | Global load efficiency | Achieved occupancy | DRAM read throughput |
|---|---|---|---|---|
| `huber_normal_double` | 8.52 ms | 25.88% | 0.965 | 8.38 GB/s |
| `huber_normal_tiled_double` | 2.44 ms | 100.00% | 0.499 | 26.57 GB/s |

Whole-call time of `huber_irls_lstsq_dev` at 1M rows: 0.133 -> 0.104 s at 6 columns, 0.390 -> 0.229 s at 12 columns. The entries are products `w * (Bp * Bq)` so a duplicated column gives identical entries; a rank-deficient system now takes the minimum-norm least-squares solve in every iteration, not only at the warm start.
