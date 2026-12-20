# `_fe_batched_cmi_groups` (grouped batched CMI: numba twin and one segmented launch per column block)

Measured 2026-12-03 on the workstation GPU (ncu reports compute capability 8.9, driver 597.13; no nsys on this box, ncu used as the GPU profiler). Workload: 100000 rows, 3 conditioning groups of 40 candidate columns each (120 columns), x levels 8, y levels 4, z levels 4 / 6 / 8. Script: `prof_cmi_groups.py` in the session scratchpad (`batched_cmi_groups_cpu` and `batched_cmi_groups_gpu`).

## Host path (cProfile)

Host cProfile of the whole driver run (`python -m cProfile -s cumtime`): `batched_cmi_groups_cpu` 2.497 s cumulative in one call, of which the numba compilation of `_grouped_cmi_njit` is most of the first call (the call is 0.47 s once warm, min of 3). `batched_cmi_groups_gpu` 4 calls 1.517 s cumulative, of which the first call pays the RawKernel NVRTC compile; `_seg_entropy` is 16 calls, 1.033 s cumulative, 4 per device call (the four joint histograms). Host time of the device path is the Python dispatch of the reductions, not the kernel.

Warm timings (no profiler): host numba twin 0.468 s per call; device path 0.063 to 0.065 s per call (7.2 times faster on this workload).

## GPU profile (ncu, `--kernel-name regex:seg_joint_counts`, 3 launches, 7 passes each)

Launches per call: one `seg_joint_counts` RawKernel launch per column block (a block holds all 120 columns at this size, grid 46875 blocks of 256 threads, 20 registers per thread), so one launch per call; the four entropies and the assembly are cupy reductions, 4 entropy reductions per call.

Occupancy: `sm__warps_active` 76.1 percent of peak sustained active warps (76.05, 76.17, 76.68 over three launches); the register limit allows 10 blocks per SM.

Throughput and utilization: `dram__throughput` 26.7 percent of peak elapsed (the atomic histogram is latency-bound, not bandwidth-bound); `sm__throughput` 8.6 percent of peak elapsed; `gpu__time_duration` 5.83 ms per launch under ncu (ncu replays the kernel, so this is above the unprofiled cost).

The whole-GPU picture: the kernel is atomic-bound and under-uses the compute and memory pipes (8.6 percent SM, 26.7 percent DRAM), so the device time is latency of the global atomics; the cupy entropy reductions are the other part of the 65 ms and are not in this kernel's figures.
