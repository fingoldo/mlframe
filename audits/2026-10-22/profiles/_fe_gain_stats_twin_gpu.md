# `_fe_gain_stats_twin_gpu` (GPU twin of the plug-in MI functions of ``_fe_gain_stats``: ``pointwise_mi``, ``plugin_mi_of_codes`` and ``paired_gain_se``.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `paired_gain_se_backend` (4000000 rows)

Device 49.67 ms per call (call returns after the result copy to the host), host kernel 113.45 ms per call; host / device = 2.28.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       16    0.075    0.005    0.075    0.005 {built-in method cupy._core.core.array}
        8    0.073    0.009    0.073    0.009 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.045    0.011    0.199    0.050 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_gain_stats_twin_gpu.py:130(paired_gain_se_dev)
        4    0.002    0.000    0.002    0.000 {method 'std' of 'cupy._core.core._ndarray_base' objects}
        8    0.001    0.000    0.152    0.019 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_gain_stats_twin_gpu.py:85(_counts)
       32    0.001    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `pmi_count` | 20 | 5.4394ms | 24.7 % |
| `pmi_diff_double` | 10 | 8.7732ms | 19.9 % |
| `cupy_var_core_float64` | 10 | 2.6023ms | 5.9 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 325.55us | 0.7 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.3020us | 0.0 % |
| `cupy_sqrt__float64_float64` | 10 | 2.0920us | 0.0 % |
| `cupy_true_divide__float64_float64_float64` | 10 | 1.7980us | 0.0 % |
| `cupy_true_divide__float64_float_float64` | 10 | 1.7630us | 0.0 % |
| `cupy_copy__float64_float64` | 10 | 1.7080us | 0.0 % |
| `cupy_sqrt__float_float64` | 10 | 1.6280us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 325.55us | 99.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.3020us | 1.0 % |
| `[CUDA memcpy HtoD]` | 40 | 5.3635ms | 48.7 % |
| `[CUDA memset]` | 80 | 591ns | 0.0 % |
| `[CUDA memcpy DtoH]` | 30 | 1.2060us | 0.0 % |

Launches per call: 13.0 kernel launches (130 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 0.976546 | 98.31% | 50.00% | 25.00% | 92.948GB/s | 1.2909GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 0.121512 | 8.84% | 100.00% | 25.00% | 4.5565GB/s | 193.82MB/s |
| `cupy_var_core_float64` | 0.249998 | 16.64% | 91.67% | 25.00% | 14.806GB/s | 184.51MB/s |
| `pmi_diff_double` | 0.915603 | 97.31% | 90.24% | 89.00% | 12.292GB/s | 4.1372GB/s |
| `pmi_count` | 0.788719 | 98.51% | 100.00% | 0.00% | 13.242GB/s | 337.11MB/s |
| `cupy_true_divide__float64_float64_float64` | 0.015619 | 6.35% | 25.00% | 25.00% | 5.9299GB/s | 232.93MB/s |
| `cupy_true_divide__float64_float_float64` | 0.015627 | 5.88% | 25.00% | 25.00% | 2.6863GB/s | 320.05MB/s |
| `cupy_sqrt__float64_float64` | 0.015625 | 6.65% | 25.00% | 25.00% | 9.2720GB/s | 118.15MB/s |
| `cupy_sqrt__float_float64` | 0.015623 | 5.37% | 0.00% | 25.00% | 4.0648GB/s | 173.81MB/s |
| `cupy_copy__float64_float64` | 0.015628 | 5.62% | 25.00% | 25.00% | 1.9887GB/s | 229.46MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Entry `plugin_mi_of_codes_backend` (4000000 rows)

Device 24.58 ms per call (call returns after the result copy to the host), host kernel 30.38 ms per call; host / device = 1.24.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.046    0.011    0.046    0.011 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.030    0.004    0.030    0.004 {built-in method cupy._core.core.array}
        4    0.019    0.005    0.099    0.025 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_gain_stats_twin_gpu.py:124(plugin_mi_of_codes_dev)
        4    0.001    0.000    0.001    0.000 {method 'mean' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.079    0.020 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_gain_stats_twin_gpu.py:109(pointwise_mi_dev)
        4    0.001    0.000    0.078    0.019 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_gain_stats_twin_gpu.py:85(_counts)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `pmi_count` | 10 | 5.0053ms | 24.3 % |
| `pmi_rows_double` | 10 | 4.5284ms | 22.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 418.60us | 2.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.2830us | 0.0 % |
| `cupy_true_divide__float64_float_float64` | 10 | 1.6350us | 0.0 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 10 | 418.60us | 99.2 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 10 | 3.2830us | 0.8 % |
| `[CUDA memcpy HtoD]` | 20 | 5.3047ms | 51.6 % |
| `[CUDA memset]` | 40 | 594ns | 0.0 % |
| `[CUDA memcpy DtoH]` | 20 | 1.0200us | 0.0 % |

Launches per call: 7.0 kernel launches (70 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, unsigned int, cuda::std::__4::plus<void>, double, cuda::std::__4::__identity>(unsigned int, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*, void, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::GridEvenShare<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600*>, cuda::std::__4::plus<void>, double*)` | 0.975272 | 98.58% | 50.00% | 25.00% | 93.318GB/s | 1.2935GB/s |
| `pmi_rows_double` | 0.911148 | 98.62% | 91.80% | 97.51% | 15.870GB/s | 7.3461GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceReduceSingleTileKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, double*, int, cuda::std::__4::plus<void>, double, double, cuda::std::__4::__identity>(unsigned int, void, cuda::std::__4::plus<void>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, unsigned int, cuda::std::__4::plus<void>>::Policy600, double*, int)` | 0.121329 | 7.24% | 100.00% | 25.00% | 5.0537GB/s | 195.49MB/s |
| `pmi_count` | 0.784936 | 98.84% | 100.00% | 0.00% | 13.362GB/s | 312.03MB/s |
| `cupy_true_divide__float64_float_float64` | 0.015619 | 4.81% | 25.00% | 25.00% | 5.1230GB/s | 249.19MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).

## Entry `pointwise_mi_backend` (4000000 rows)

Device 37.60 ms per call (call returns after the result copy to the host), host kernel 30.27 ms per call; host / device = 0.80.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.110    0.014    0.110    0.014 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.034    0.004    0.034    0.004 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.084    0.021 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_gain_stats_twin_gpu.py:109(pointwise_mi_dev)
        4    0.001    0.000    0.082    0.021 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_gain_stats_twin_gpu.py:85(_counts)
       16    0.000    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
       16    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `pmi_count` | 10 | 5.2118ms | 16.8 % |
| `pmi_rows_double` | 10 | 4.3516ms | 14.1 % |
| `[CUDA memcpy HtoD]` | 20 | 5.4824ms | 35.4 % |
| `[CUDA memcpy DtoH]` | 20 | 5.2066ms | 33.6 % |
| `[CUDA memset]` | 40 | 977ns | 0.0 % |

Launches per call: 2.0 kernel launches (20 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `pmi_rows_double` | 0.910404 | 98.87% | 91.80% | 98.40% | 15.995GB/s | 7.2565GB/s |
| `pmi_count` | 0.796235 | 99.28% | 100.00% | 0.00% | 13.264GB/s | 207.93MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
