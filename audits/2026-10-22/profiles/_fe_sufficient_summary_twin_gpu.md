# `_fe_sufficient_summary_twin_gpu` (GPU twin of ``_fe_sufficient_summary._shannon_entropy_nats``: the plug-in Shannon entropy (nats) of an integer-coded array.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `shannon_entropy_nats_backend` (1000000 rows)

Device 3.74 ms per call (call returns after the result copy to the host), host kernel 1.27 ms per call; host / device = 0.34.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       12    0.009    0.001    0.009    0.001 {method 'item' of 'cupy._core.core._ndarray_base' objects}
        4    0.004    0.001    0.004    0.001 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.016    0.004 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_sufficient_summary_twin_gpu.py:58(shannon_entropy_nats_dev)
        4    0.000    0.000    0.000    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 {method 'max' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 {method 'sum' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `hist_codes` | 10 | 681.09us | 29.9 % |
| `cupy_copy__int64_int64` | 10 | 163.94us | 7.2 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 89.177us | 3.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 2.5630us | 0.1 % |
| `entropy_bins` | 10 | 2.4570us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::std::__4::plus<void>>::Policy600, __int64*, __int64*, unsigned int, cuda::std::__4::plus<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::std::__4::plus<void>>::Policy600, __int64*, unsigned int)` | 10 | 2.2780us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 10 | 89.177us | 97.2 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 10 | 2.5630us | 2.8 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::std::__4::plus<void>>::Policy600, __int64*, __int64*, unsigned int, cuda::std::__4::plus<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::std::__4::plus<void>>::Policy600, __int64*, unsigned int)` | 10 | 2.2780us | 100.0 % |
| `[CUDA memcpy HtoD]` | 10 | 1.3338ms | 58.5 % |
| `[CUDA memcpy DtoH]` | 30 | 861ns | 0.1 % |
| `[CUDA memset]` | 20 | 739ns | 0.1 % |

Launches per call: 9.0 kernel launches (90 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `hist_codes` | 0.804853 | 99.27% | 100.00% | 0.00% | 14.058GB/s | 659.36MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, __int64*, int, cuda::__4::maximum<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::__4::maximum<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, int)` | 0.123557 | 6.86% | 100.00% | 25.00% | 7.4184GB/s | 605.64MB/s |
| `entropy_bins` | 0.015623 | 8.37% | 100.00% | 0.00% | 3.7046GB/s | 211.93MB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600, __int64*, unsigned int, cuda::__4::maximum<void>, __int64, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::__4::maximum<void>>::Policy600*>, cuda::__4::maximum<void>, __int64*)` | 0.708004 | 92.84% | 50.01% | 25.00% | 86.609GB/s | 4.5252GB/s |
| `cupy_copy__int64_int64` | 0.904156 | 98.09% | 100.00% | 100.00% | 45.378GB/s | 43.634GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::std::__4::plus<void>>::Policy600, __int64*, __int64*, unsigned int, cuda::std::__4::plus<void>, __int64, __int64, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<__int64, unsigned int, cuda::std::__4::plus<void>>::Policy600, __int64*, unsigned int)` | 0.123662 | 9.07% | 100.00% | 25.00% | 5.3829GB/s | 267.82MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
