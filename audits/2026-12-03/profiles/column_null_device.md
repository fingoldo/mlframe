# Single-column credit null draws on the device (2026-12-03)

Module: src/mlframe/feature_selection/filters/_unary_credit_stats_gpu.py. Probe: D:\Temp\exp\nvp_target.py (48 batches of k=50 draws, n=10000, 28 forms). Counters: nvprof 12.8 with CUPTI on PATH, one metric per run (metrics are reliable; the NativeCommandError text is only nvprof's stderr).

| kernel | achieved occupancy | SM efficiency | gld efficiency | gst efficiency | note |
|---|---|---|---|---|---|
| column_null_fused (per-draw block, fused reduction) | 0.65 | 46% | 52% | 25% | was: one block for all draws, occupancy 0.03, SM 10% (first version) |
| signed_draws (sign generation, row-contiguous threads) | 0.88 | 90% | 100% | 100% | was gld 36% with draw-contiguous threads |

Batch time (k=50, n=10000, 28 forms, synchronized): 4.3 ms first version, 1.9 ms with the fused reduction, see the log of this session for the current figure.

Open: gld of column_null_fused (52%) — the remaining loads are the per-form gate and norm arrays read through the gate index, not contiguous when the gate has holes. KTC is not wired: the floor keeps the host path until a sweep is done on this table's kernels.
