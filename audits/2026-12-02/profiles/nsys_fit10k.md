# nsys profile: 10000x5 MRMR fit (2026-12-02)

Tool: Nsight Systems 2024.6.2, trace cuda+nvtx, sample none. Report: D:\Temp\exp\fit10k.nsys-rep.

| metric | value |
|---|---|
| total GPU kernel time | 4.2 s |
| total memcpy + memset time | 0.152 s |
| H2D copies | 3809 (137 ms in total, median 512 B) |
| D2H copies | 2273 (14 ms in total) |
| top kernel | radix_select_f32_v5, 116 calls, 822 ms |
| second | fleuret_cmi_blocks, 59 calls, 737 ms (avg 12.5 ms) |

Reading: GPU kernel time is about 17 % of the ~25 s wall. Copies take under 0.2 s. The wall is host-side orchestration, matching project_mrmr_small_fit_is_latency_bound_2026_12_02.

Not settled by this report: which stage launches each kernel. nsys did not carry NVTX ranges for the stages, so the mapping from kernel to check_prospective_pairs / credit_target_choice is still open.
