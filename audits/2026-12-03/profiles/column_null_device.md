# Single-column credit null draws on the device (2026-12-03)

Module: src/mlframe/feature_selection/filters/_unary_credit_stats_gpu.py. Probe: D:\Temp\exp\nvp_target.py (48 batches of k=50 draws, n=10000, 28 forms). Counters: nvprof 12.8 with CUPTI on PATH, one metric per run (metrics are reliable; the NativeCommandError text is only nvprof's stderr).

| kernel | achieved occupancy | SM efficiency | gld efficiency | gst efficiency | note |
|---|---|---|---|---|---|
| column_null_fused (per-draw block, fused reduction) | 0.65 | 46% | 52% | 25% | was: one block for all draws, occupancy 0.03, SM 10% (first version) |
| signed_draws (sign generation, row-contiguous threads) | 0.88 | 90% | 100% | 100% | was gld 36% with draw-contiguous threads |

Batch time (k=50, n=10000, 28 forms, synchronized): 4.3 ms first version, 1.9 ms with the fused reduction, see the log of this session for the current figure.

Open: gld of column_null_fused (52%) — the remaining loads are the per-form gate and norm arrays read through the gate index, not contiguous when the gate has holes. KTC is not wired: the floor keeps the host path until a sweep is done on this table's kernels.

## Optimization pass (2026-12-03, same session)

Probe with the realistic gate (12 of 28 forms gated, `D:\Temp\exp
vp_gate_ab.py`, 25 batches of k=50, n=10000). Counters: nvprof 12.8, one metric per run.

| kernel | before: occ / SM / gld / gst | after: occ / SM / gld / gst |
|---|---|---|
| column_null_fused | 0.657 / 76.7% / 37.7% / 25.0% | 0.651 / 75.4% / 52.8% / 25.0% |
| signed_draws | 0.878 / 96.6% / 100% / 100% | 0.877 / 96.4% / 100% / 100% |

The all-gated probe (`D:\Temp\exp
vp_target.py`, unchanged shape) for the first version gives column_null_fused occ 0.647, SM 60.8%, gld 52.0%, gst 25.0%. The SM figure is the average over 15 invocations; the 46% in the table above was a different sampling.

GPU time per call, nvprof summary (realistic gate):

| kernel | before (all 28 forms in the GEMM) | after (identity + 12 gated forms) |
|---|---|---|
| dgemm_largek (signed @ stacked_T, FP64) | 1.44 ms, 89% of GPU time | 0.82 ms, 83% |
| signed_draws | 67 us | 67 us |
| column_null_fused | 22 us, 1.4% | 22 us, 2.3% |

Wall (synchronized, warm, interleaved in one process, `D:\Temp\expb_column_null.py`, median of 7 rounds of 10 calls, k=50, n=10000, 28 forms, 12 gated): HEAD 2.44 ms, after 1.48 ms. A separate run of the same shape gave HEAD 1.72 ms and after 1.17 ms; the GPU was at 65 to 76 C during the session, so absolute figures carry about 20 percent variance, the A/B ratio does not.

Host draw batch (`null_residuals` + `_scores` + gate max + omnibus, the `draw_stats` closure's work): 12.6 to 19 ms per k=50 batch across the runs of this session (13.3 ms in the A/B run). The device batch wins by about 9x on this shape, resident, with the per-call sync.

Tried and not kept:
- `draw_products_fused` (signs generated and summed inside one kernel over 1024-row segments, `PRODUCTS_FUSED`): 1.41 ms GPU time per call with a barrier per form (38 barriers per block), 1.19 ms with one barrier; in the A/B 1.50 ms against 1.48 ms for the GEMM. Its sign stream equals the explicit-sign path to 1e-18 (scratch check). Retry condition: a layout that keeps the per-draw segment in registers, or a card with more DP throughput.
- One-warp reduction block for gates of at most 32 forms (`REDUCE_SMALL_BLOCK`): 1.44 ms against 1.49 ms median, minimums equal; within noise, not the default. The column_null_fused load efficiency does not move with it (the gather is now contiguous; the remaining loss is not explained by the measurement, the cause is a hypothesis, the 12-lane access pattern, not tested).

Open:
- The GEMM is FP64 on a GeForce card (1/32 rate); its cost is the column count. The sign-flip statistics need the float64 products (test tolerance 1e-9), so a float32 product is not taken.
- column_null_fused is 2 percent of the device batch; its gld figure is the worst counter but not the time.
- KTC gate not measured: `DEVICE_FALLBACK_ROWS` stays at 1e12 (host by default). The device path wins the batch; the gate decides whether it runs in a fit.
