# `_hermite_robust_twin_gpu` (GPU twin of ``_hermite_robust._huber_irls_lstsq``: the Huber IRLS loop with every row-wise pass and every order statistic on the device.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `huber_irls_backend` (400000 rows)

Device 62.28 ms per call (call returns after the result copy to the host), host kernel 134.94 ms per call; host / device = 2.17.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       20    0.144    0.007    0.144    0.007 {built-in method cupy_backends.cuda.libs.cusolver.dgesvd}
       32    0.041    0.001    0.041    0.001 D:\Temp\wt2\src\mlframe\feature_selection\filters\hermite_fe\_hermite_robust_twin_gpu.py:383(_radix_median)
        4    0.023    0.006    0.118    0.029 D:\Temp\wt2\src\mlframe\feature_selection\filters\hermite_fe\_hermite_robust_twin_gpu.py:407(_warm_start)
       20    0.019    0.001    0.188    0.009 D:\ProgramData\anaconda3\Lib\site-packages\cupy\linalg\_solve.py:131(lstsq)
       44    0.014    0.000    0.014    0.000 {built-in method cupy._core.core.array}
       36    0.013    0.000    0.013    0.000 {method 'get' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `void geqr2_gmem_domino<double, double, int=9>(int, int, double*, int, double*, int*, int*)` | 10 | 5.7822ms | 14.6 % |
| `huber_normal_tiled_double` | 50 | 1.0530ms | 13.3 % |
| `huber_rs_hist` | 1280 | 36.122us | 11.7 % |
| `void gemv2T_kernel_val<int, int, double, double, double, double, int=128, int=16, int=2, int=2, bool=0, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int, double, double)` | 20 | 2.2220ms | 11.2 % |
| `void dgemm_largek<bool=1, bool=0, int=4, int=4, int=4, int=3, int=3, int=18>(double*, double const *, double const *, int, int, int, int, int, int, double const *, double const *, double, double, int, int, int*, int*)` | 10 | 3.7037ms | 9.3 % |
| `void gemmSN_NN_kernel<double, int=128, int=2, int=4, int=8, int=3, int=4, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 130 | 231.93us | 7.6 % |
| `huber_rs_step` | 1280 | 21.702us | 7.0 % |
| `huber_resid_double` | 40 | 302.06us | 3.0 % |
| `cupy_copy__float64_float64` | 50 | 225.35us | 2.9 % |
| `void lacpy_kernel<double, double, int=5, int=3>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64, int, int, __int64)` | 180 | 49.417us | 2.2 % |
| `huber_rs_fill_double` | 80 | 64.415us | 1.3 % |
| `void larft_vtv_32<double, int=128>(__int64, __int64, double const *, __int64, __int64, double*, __int64, __int64)` | 60 | 74.433us | 1.1 % |
| `void batch_eye_kernel<double, int=5, int=3>(__int64, __int64, double*, __int64, __int64, int)` | 110 | 25.256us | 0.7 % |
| `void dot_kernel<double, int=128, int=0, cublasDotParams<cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>>(double const )` | 10 | 263.76us | 0.7 % |
| `void larfg_kernel_fast<double, double, int=6>(__int64, double*, __int64, double*, __int64, __int64, double*, __int64)` | 450 | 4.6280us | 0.5 % |
| `void orgqr_step1_kernel<double, int=5, int=3>(int, int, int, double*, int)` | 60 | 25.333us | 0.4 % |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_RVF_kernel_v3<double, double, int=16, int=32>(int, int, double const *, double const , double*, int)` | 470 | 2.8020us | 0.3 % |
| `cupy_subtract__float64_float64_float64` | 10 | 96.745us | 0.2 % |
| `void _GLOBAL__N__6c81ef75_7_lasr_cu_c550f64e_51192::lasr_LVF_kernel_v2<double, double, int=8, int=32>(int, int, double const *, double const , double*, int)` | 470 | 2.0030us | 0.2 % |
| `void ger_kernel<double, double, int=256, int=5, bool=0>(cublasGerParams<double, double>)` | 500 | 1.7300us | 0.2 % |
| `void cuds_gemv_t_kernel<double, int=8, int=1>(int, int, double const *, __int64, double const *, int, double const *, double const *, double, double, int, double*, int, int)` | 250 | 2.7160us | 0.2 % |
| `cupy_square__float64_float64` | 10 | 67.673us | 0.2 % |
| `void larf_minus_tau<double>(double const *, double*)` | 500 | 1.1320us | 0.1 % |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=1, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 150 | 3.0250us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 40.816us | 0.1 % |
| `void gebd2_set_D<double, double>(__int64, __int64, double*, double*, double const *, double*)` | 300 | 1.2930us | 0.1 % |
| `void rot_kernel_val<double, double, double, double>(cublasRotParamsVal<double, double, double>)` | 180 | 2.0370us | 0.1 % |
| `void gebd2_set_AII<double, double>(double*, double const *)` | 300 | 1.1420us | 0.1 % |
| `void gemmSN_TN_kernel<double, int=128, int=16, int=2, int=4, int=6, int=7, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(cublasGemmSmallNParams<double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double>)` | 50 | 6.7700us | 0.1 % |
| `void larft_T_32<double, int=256>(int, double*, int, __int64, double const *, __int64)` | 60 | 5.0890us | 0.1 % |
| `void gebd2_set_AIIP1<double, double>(double*, double const *)` | 250 | 1.1300us | 0.1 % |
| `void gebd2_set_E<double, double>(__int64, double*, double*)` | 250 | 1.0990us | 0.1 % |
| `void ormqr_cta_kernel<double, int=4, int=0>(__int64, __int64, __int64, double const *, __int64, __int64, double const *, __int64, double*, __int64, __int64, __int64, __int64, __int64, int)` | 50 | 5.2920us | 0.1 % |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=2, int=4, int=4, int=1, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 80 | 3.1320us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, double*, unsigned int, nan_handling_max<double>, double, double, cuda::std::__4::__identity>(unsigned int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, unsigned int)` | 50 | 4.5770us | 0.1 % |
| `void gemv2N_kernel<int, int, double, double, double, double, int=128, int=2, int=4, int=4, int=11, bool=0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double>>(int)` | 50 | 4.0670us | 0.1 % |
| `huber_rs_store` | 160 | 1.1730us | 0.1 % |
| `huber_rs_init` | 160 | 1.1230us | 0.1 % |
| `void scal_kernel_val<double, double>(cublasScalParamsVal<double, double>)` | 80 | 1.8950us | 0.0 % |
| `huber_rs_pick` | 80 | 1.7150us | 0.0 % |
| `void transpose_readWrite_alignment_kernel<double, double, int=1, bool=1, int=6, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 50 | 2.6000us | 0.0 % |
| `huber_check` | 40 | 3.0070us | 0.0 % |
| `cupy_cub_sum_with_dtype_pass1` | 50 | 2.2700us | 0.0 % |
| `huber_zero` | 90 | 1.2600us | 0.0 % |
| `cupy_scan_naive` | 50 | 2.2200us | 0.0 % |
| `cupy_cub_sum_with_dtype_pass2` | 50 | 2.1140us | 0.0 % |
| `void gemmk1_kernel<int, double, int=256, int=5, bool=0, bool=0, bool=1, bool=0, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>, double, int=0>(cublasGemmk1Params<double, double const , cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double const >, double, biasType<cublasGemvTensorStridedBatched<double const >::value_type, double>::type>)` | 50 | 2.0900us | 0.0 % |
| `cupy_true_divide__float_float64_float64` | 50 | 2.0730us | 0.0 % |
| `void larfg_set_tau_zero<double>(double*, __int64, int)` | 100 | 1.0040us | 0.0 % |
| `cupy_multiply__float64_float64_float64` | 50 | 1.7520us | 0.0 % |
| `cupy_less_equal__float64_float64_bool` | 50 | 1.7180us | 0.0 % |
| `void shift_householder_vector_byRow<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 50 | 1.6080us | 0.0 % |
| `cupy_multiply__float_float64_float64` | 50 | 1.5770us | 0.0 % |
| `cupy_subtract__int32_int32_int32` | 50 | 1.4730us | 0.0 % |
| `cupy_fill` | 50 | 1.2810us | 0.0 % |
| `copy_info_kernel(int, int*)` | 50 | 1.1940us | 0.0 % |
| `cupy_cub_all_pass1` | 20 | 2.2370us | 0.0 % |
| `cupy_cub_all_pass2` | 20 | 2.0860us | 0.0 % |
| `cupy_isfinite__float64_bool` | 20 | 1.9340us | 0.0 % |
| `void reduce_1Block_kernel<double, int=128, int=7, cublasGemvTensorStridedBatched<double>, cublasGemvTensorStridedBatched<double const >, cublasGemvTensorStridedBatched<double>>(double const *, double, double, int, double const *, double, cublasGemvTensorStridedBatched<double>, double const , cublasPointerMode_t, cublasLtEpilogue_t, cublasGemvTensorStridedBatched<biasType<double const value_type, double>::type const >)` | 10 | 3.7280us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.3690us | 0.0 % |
| `void geqrf_copy_R_kernel<double, int=5, int=3>(__int64, double const *, __int64, double*, __int64)` | 10 | 1.9070us | 0.0 % |
| `cupy_not_equal__int32_int_bool` | 10 | 1.4400us | 0.0 % |
| `void scal_kernel<double, double, int=1, bool=1, int=6, int=4, int=4, int=4>(cublasTransposeParams<double>, double const *, double*, double const *)` | 10 | 1.4070us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, double*, unsigned int, nan_handling_max<double>, double, double, cuda::std::__4::__identity>(unsigned int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, nan_handling_max<double>>::Policy600, double*, unsigned int)` | 50 | 4.5770us | 100.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 40.816us | 92.4 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.3690us | 7.6 % |
| `[CUDA memcpy HtoD]` | 2010 | 17.967us | 9.1 % |
| `[CUDA memcpy DtoH]` | 270 | 808ns | 0.1 % |
| `[CUDA memset]` | 70 | 610ns | 0.0 % |

Launches per call: 935.0 kernel launches (9350 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `huber_normal_tiled_double` | 0.496849 | 98.58% | 100.00% | 0.00% | 23.972GB/s | 569.57MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Tiled normal-equation kernel (2026-12-04)

`huber_normal_tiled` replaces the one-row-per-thread `huber_normal` as the default (the earlier kernel stays behind `normal="rows"`). A block stages a 128-row tile in shared memory with coalesced loads of the row-major design, each thread owns one (entry, row subset) pair and one atomicAdd per entry closes the block. 1M rows x 6 columns, nvprof, 4 calls:

| Kernel | Time per call | Global load efficiency | Achieved occupancy | DRAM read throughput |
|---|---|---|---|---|
| `huber_normal_double` | 8.52 ms | 25.88% | 0.965 | 8.38 GB/s |
| `huber_normal_tiled_double` | 2.44 ms | 100.00% | 0.499 | 26.57 GB/s |

Whole-call time of `huber_irls_lstsq_dev` at 1M rows: 0.133 -> 0.104 s at 6 columns, 0.390 -> 0.229 s at 12 columns. The entries are products `w * (Bp * Bq)` so a duplicated column gives identical entries; a rank-deficient system now takes the minimum-norm least-squares solve in every iteration, not only at the warm start.
