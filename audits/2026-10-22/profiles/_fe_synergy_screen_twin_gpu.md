# `_fe_synergy_screen_twin_gpu` (GPU twin of ``_fe_synergy_screen._combo_mm_mi_njit``: Miller-Madow-corrected MI (nats, >= 0) between the joint of ``order`` code columns and the target.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `combo_mm_mi_backend` (1000000 rows)

Device 7.39 ms per call (call returns after the result copy to the host), host kernel 4.87 ms per call; host / device = 0.66.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.017    0.004    0.017    0.004 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       12    0.010    0.001    0.010    0.001 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.029    0.007 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_synergy_screen_twin_gpu.py:83(combo_mm_mi_dev)
        4    0.001    0.000    0.001    0.000 {method 'sum' of 'cupy._core.core._ndarray_base' objects}
       16    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
       16    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `mm_count` | 10 | 887.14us | 17.6 % |
| `mm_terms_double` | 10 | 3.5550us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 10 | 2.6490us | 0.1 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 10 | 2.6490us | 100.0 % |
| `[CUDA memcpy HtoD]` | 30 | 1.3850ms | 82.2 % |
| `[CUDA memset]` | 40 | 572ns | 0.1 % |
| `[CUDA memcpy DtoH]` | 20 | 832ns | 0.0 % |

Launches per call: 4.0 kernel launches (40 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `mm_terms_double` | 0.060884 | 8.02% | 98.04% | 87.50% | 3.0063GB/s | 397.82MB/s |
| `mm_count` | 0.805139 | 97.80% | 58.33% | 0.00% | 30.803GB/s | 1.0159GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, unsigned int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int)` | 0.120705 | 8.95% | 100.00% | 25.00% | 5.0535GB/s | 155.44MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
