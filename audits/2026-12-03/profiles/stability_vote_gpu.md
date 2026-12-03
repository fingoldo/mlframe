# Stability vote device path: profile (2026-12-03)

Module: `src/mlframe/feature_selection/filters/_fe_stability_vote.py`
Host: GTX 1050 Ti (sm_61), CUDA 12.8, nvprof. The GPU was shared with other sessions' pytest and profiling runs during this work, so timings carry contention noise.
Probe: `D:\Temp\exp\probe_vote.py`. A 10000 x 5 frame (columns c0..c4), 20 `unary_binary` recipes (10 pairs x mul/add), k=5, quorum 0.6, nbins=10. Device path forced with `MLFRAME_FE_VOTE_DEVICE=1`, host with `0`. Both give the same verdict set (15 recipes fail the quorum, identical in both).

## Wall time (synchronized, 1 warm-up, median of 7)

| path | run | median | min |
|---|---|---|---|
| host (`MLFRAME_FE_VOTE_DEVICE=0`) | HEAD code | 0.1680 s | 0.1373 s |
| device (`MLFRAME_FE_VOTE_DEVICE=1`) | HEAD code | 0.1379 s | 0.1228 s |
| host | with marginal-MI memo (not kept) | 0.1630 s | 0.1501 s |
| device | with marginal-MI memo (not kept) | 0.1233 s | 0.1169 s |

## GPU time and launches (one profiled device call, nvprof `--print-gpu-summary`)

- 45 distinct kernels, 1220 launches, 5.6 ms of GPU busy time against about 140 ms of wall time. The device path is host-launch bound, not GPU bound.
- Largest by GPU time: `cupy_cub_sum` (10 calls, 160 us avg, 28.5%), CUB `DeviceMergeSort` block-sort and merge kernels (about 26% together, from the quantile binner), `cupy_less_equal`, then many 1 to 2 us elementwise kernels (`cupy_where`, `cupy_multiply`, `cupy_add`, `cupy_copy`, `cupy_isfinite`).

## Counters per kernel (before = HEAD code)

Counter values are invocation-averaged `Avg` figures from nvprof. Full table: `D:\Temp\exp\table_before.md`.

| kernel | invocations | achieved_occupancy | sm_efficiency | gld_efficiency | gst_efficiency |
|---|---|---|---|---|---|
| `cupy_fill` | 10 | 0.02 | 3.58 | 0.00 | - |
| `cupy_take` | 20 | 0.04 | 10.38 | - | - |
| `cupy_cub_any` | 10 | 0.03 | 39.40 | - | - |
| `void cub::CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_1` | 10 | 0.03 | 12.00 | 20.68 | 83.41 |
| `_ZN3cub63CUB_200800_SM_500_520_600_610_700_750_800_860_890_900_1000_12` | 20 | 0.44 | 26.83 | 0.00 | 99.55 |
| `cupy_cub_sum` | 10 | 0.39 | 76.80 | - | - |
| `cupy_where__bool_float64_float64_float64` | 110 | 0.15 | 24.92 | 92.61 | 99.92 |
| `cupy_where__bool_float_float64_float64` | 10 | - | - | 98.24 | 99.11 |
| `cupy_multiply__float64_float64_float64` | 50 | - | - | 100.00 | 100.00 |
| `cupy_multiply__float64_float_float64` | 10 | - | - | 91.67 | 91.67 |
| `cupy_greater__float64_float64_bool` | 10 | - | - | 76.09 | 92.08 |
| `cupy_add__float32_float64_float64` | 10 | - | - | 98.81 | 99.11 |
| `cupy_subtract__float_float64_float64` | 10 | - | - | 91.67 | 91.67 |
| `cupy_less_equal__float64_float64_bool` | 10 | - | - | 72.85 | 99.99 |
| `cupy_multiply__float32_float64_float64` | 20 | - | - | 95.30 | 99.11 |
| `cupy_subtract__float64_int64_float64` | 10 | - | - | 91.67 | 91.67 |
| `cupy_true_divide__float64_float_float64` | 10 | - | - | 91.67 | 91.67 |
| `cupy_add__float64_float64_float64` | 50 | - | - | 100.00 | 100.00 |
| `cupy_subtract__float32_float64_float64` | 10 | - | - | 98.81 | 99.11 |
| `cupy_linspace__float_float_float64` | 10 | - | - | 0.00 | 91.67 |
| `cupy_subtract__float32_float32_float32` | 10 | - | - | 98.21 | 98.21 |
| `cupy_greater_equal__float64_float_bool` | 10 | - | - | 91.67 | 34.38 |
| `cupy_equal__float64_float64_bool` | 30 | - | - | - | 89.29 |
| `cupy_bitwise_and__bool_bool_bool` | 20 | - | - | - | 92.08 |

## Counter reading

- Occupancy is the worst figure: 0.02 to 0.04 for the elementwise and fill kernels that run on about 2000 elements per fold (one block each), and 0.39 to 0.44 for the sort and sum kernels. Grids are too small to fill the 6 SMs.
- sm_efficiency is low for the same small kernels (3.6 to 40 percent).
- gld and gst efficiency are high (90 to 100 percent) for the elementwise kernels, so memory access is not the bottleneck. Their bottleneck is the number of launches.

## After (final file = HEAD)

- The one optimization tried, a per-(operand, fold) memo of the operand marginal MI, cut host marginal-MI calls from 236 to 125 and saved about 0.01 s of host-side time. It did not change any GPU kernel.
- Under nvprof metric replay (`gld_efficiency`, `gst_efficiency`) that build crashed the process with exit code -1073740791 (0xC0000409). The original code under the same `gld_efficiency` run completes. The crash was not diagnosed. The change was reverted, so the final file is byte-identical to HEAD.
- Because the GPU kernel sequence is identical to HEAD, the counter table above is also the state of the final file. The `achieved_occupancy` and `sm_efficiency` figures re-collected on the memo build match the table within rounding.

## Device versus host at the fit shape

On this 10000 x 5 probe the device route measured 0.138 s against host 0.168 s (HEAD code, one session). This is about 18 percent faster on this run. The gap is inside the run-to-run contention noise, so it is not claimed as a win. The KTC gate `_vote_device_chosen` stays the decision point and was not changed.

## Not done in this file

The launch count is set by the per-recipe materialisation in `engineered_recipes/_recipe_unary_binary_gpu.py` (`apply_unary_binary_gpu_resident`, 100 calls, about 0.6 ms of Python and launch overhead each) and by the per-fold quantile binner. Batching those across recipes would cut the launches, but it is outside the scope of this file. That is the lever for the occupancy figure.
