# `_fe_dominant_candidate_twin_gpu` (GPU twin of ``_fe_dominant_candidate._entropy_and_bias``: ``(H(y), bias of the plug-in MI)`` of non-negative integer target codes, in nats.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `entropy_and_bias_backend` (1000000 rows)

Device 3.94 ms per call (call returns after the result copy to the host), host kernel 1.43 ms per call; host / device = 0.36.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.006    0.002    0.014    0.003 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_dominant_candidate_twin_gpu.py:93(entropy_and_bias_dev)
        4    0.003    0.001    0.003    0.001 {built-in method cupy._core.core.array}
        4    0.003    0.001    0.003    0.001 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 {method 'max' of 'cupy._core.core._ndarray_base' objects}
        8    0.000    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
        8    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `code_hist` | 10 | 665.12us | 31.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 84.294us | 3.9 % |
| `entropy_bias_double` | 10 | 7.3600us | 0.3 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 2.6840us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 84.294us | 96.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 2.6840us | 3.1 % |
| `[CUDA memcpy HtoD]` | 10 | 1.3827ms | 64.5 % |
| `[CUDA memcpy DtoH]` | 20 | 924ns | 0.1 % |
| `[CUDA memset]` | 20 | 596ns | 0.1 % |

Launches per call: 6.0 kernel launches (60 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `entropy_bias_double` | 0.030358 | 11.11% | 100.00% | 25.00% | 2.1432GB/s | 77.867MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 0.123557 | 6.85% | 100.00% | 25.00% | 8.4000GB/s | 450.77MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 0.711910 | 96.29% | 50.01% | 25.00% | 92.162GB/s | 2.6998GB/s |
| `code_hist` | 0.809865 | 99.24% | 100.00% | 0.00% | 13.172GB/s | 493.67MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
