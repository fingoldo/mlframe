# `_cat_triple_fe_twin_gpu` (GPU twin of the plug-in mutual-information terms of ``_cat_triple_fe.triple_interaction_information``: ``II3(a, b, c; y)``.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `ii3_codes_backend` (1000000 rows)

Device 14.94 ms per call (call returns after the result copy to the host), host kernel 184.13 ms per call; host / device = 12.33.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.023    0.006    0.023    0.006 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       64    0.021    0.000    0.021    0.000 {built-in method cupy._core.core.array}
       24    0.011    0.000    0.012    0.001 D:\Temp\wt2\src\mlframe\feature_selection\filters\_cat_triple_fe_twin_gpu.py:104(<genexpr>)
       12    0.002    0.000    0.002    0.000 {method 'max' of 'cupy._core.core._ndarray_base' objects}
        4    0.002    0.000    0.061    0.015 D:\Temp\wt2\src\mlframe\feature_selection\filters\_cat_triple_fe_twin_gpu.py:107(ii3_dev)
       40    0.001    0.000    0.001    0.000 {method 'reduce' of 'numpy.ufunc' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `ii3_count` | 10 | 4.8732ms | 46.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 30 | 83.002us | 2.4 % |
| `ii3_mi` | 10 | 8.7610us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 30 | 2.3590us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 30 | 83.002us | 97.2 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 30 | 2.3590us | 2.8 % |
| `[CUDA memcpy HtoD]` | 120 | 451.38us | 51.3 % |
| `[CUDA memcpy DtoH]` | 40 | 1.2680us | 0.1 % |
| `[CUDA memset]` | 40 | 622ns | 0.0 % |

Launches per call: 14.0 kernel launches (140 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `ii3_mi` | 0.141757 | 41.72% | 74.83% | 25.00% | 3.5955GB/s | 539.49MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 0.123468 | 8.19% | 100.00% | 25.00% | 7.1210GB/s | 546.65MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 0.709368 | 96.65% | 50.01% | 25.00% | 91.468GB/s | 4.3341GB/s |
| `ii3_count` | 0.836364 | 98.00% | 94.23% | 0.00% | 32.147GB/s | 657.97MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
