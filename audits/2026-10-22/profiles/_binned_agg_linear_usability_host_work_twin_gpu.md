# `_binned_agg_linear_usability_host_work_twin_gpu` (GPU twin of the permutation work of ``_binned_agg_linear_usability.linear_usability_keeps``: per draw, the argsort of the uniform cell keys, the)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `binned_agg_top_gains_backend` (32000 rows)

Device 21.32 ms per call (call returns after the result copy to the host), host kernel 114.51 ms per call; host / device = 5.37.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.073    0.018    0.073    0.018 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       52    0.007    0.000    0.007    0.000 {built-in method cupy._core.core.array}
        4    0.002    0.000    0.084    0.021 D:\Temp\wt2\src\mlframe\feature_selection\filters\_binned_agg_linear_usability_host_work_twin_gpu.py:258(top_gains_dev)
        4    0.001    0.000    0.001    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_gpu_bitonic_rank.py:249(sort_u64_rows_tiled)
        4    0.000    0.000    0.000    0.000 {method 'max' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.000    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `linear_gains_once` | 10 | 14.958ms | 74.8 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceSegmentedReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, int, nan_handling_max<double>>::Policy600, double*, double*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::TransformInputIterator<int, _arange, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::CountingInputIterator<int, __int64>, __int64>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::TransformInputIterator<int, _arange, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::CountingInputIterator<int, __int64>, __int64>, int, nan_handling_max<double>, double, double>(int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, int, nan_handling_max<double>>::Policy600, int, double*, int)` | 10 | 1.6416ms | 8.2 % |
| `bitonic_tile_u64` | 50 | 317.99us | 8.0 % |
| `cupy_copy__int32_int32` | 10 | 303.81us | 1.5 % |
| `pack_keys` | 10 | 153.60us | 0.8 % |
| `cupy_bitwise_and__uint64_uint_uint64` | 10 | 151.61us | 0.8 % |
| `cupy_copy__uint64_int32` | 10 | 95.865us | 0.5 % |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceSegmentedReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, int, nan_handling_max<double>>::Policy600, double*, double*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::TransformInputIterator<int, _arange, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::CountingInputIterator<int, __int64>, __int64>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::TransformInputIterator<int, _arange, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::CountingInputIterator<int, __int64>, __int64>, int, nan_handling_max<double>, double, double>(int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, int, nan_handling_max<double>>::Policy600, int, double*, int)` | 10 | 1.6416ms | 100.0 % |
| `[CUDA memcpy HtoD]` | 130 | 80.854us | 5.3 % |
| `[CUDA memcpy DtoH]` | 10 | 49.958us | 0.2 % |

Launches per call: 12.0 kernel launches (120 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `cupy_copy__uint64_int32` | 0.882116 | 97.21% | 50.00% | 100.00% | 60.128GB/s | 29.057GB/s |
| `pack_keys` | 0.875832 | 98.17% | 100.00% | 100.00% | 38.339GB/s | 49.749GB/s |
| `cupy_bitwise_and__uint64_uint_uint64` | 0.889438 | 97.88% | 100.00% | 100.00% | 45.881GB/s | 43.825GB/s |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::DeviceSegmentedReduceKernel<cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, int, nan_handling_max<double>>::Policy600, double*, double*, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::TransformInputIterator<int, _arange, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::CountingInputIterator<int, __int64>, __int64>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::TransformInputIterator<int, _arange, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::CountingInputIterator<int, __int64>, __int64>, int, nan_handling_max<double>, double, double>(int, double, nan_handling_max<double>, cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1200::detail::reduce::policy_hub<double, int, nan_handling_max<double>>::Policy600, int, double*, int)` | 0.500302 | 99.03% | 75.00% | 22.17% | 2.9977GB/s | 565.87MB/s |
| `cupy_copy__int32_int32` | 0.824884 | 99.09% | 12.50% | 100.00% | 82.463GB/s | 11.045GB/s |
| `linear_gains_once` | 0.496524 | 97.08% | 55.24% | 15.10% | 18.167GB/s | 24.194GB/s |
| `bitonic_tile_u64` | 0.464933 | 98.43% | 100.00% | 100.00% | 29.836GB/s | 28.123GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
