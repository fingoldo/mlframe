# Credit column-null draws: GPU profile (2026-12-03, GTX 1050 Ti, sm_61, float32 criterion)

Host: nvprof 12.8 with CUPTI on PATH, elevated shell (counters recorded). Workload: one batch of 40 sign-flip draws,
n = 10000 rows, 28 candidate forms, `draw_once.py` (`column_draw_stats_dev`).

## Where the GPU time goes (one batch, --print-gpu-summary)

| Kernel | Share of GPU time | Avg time |
|---|---|---|
| sgemm_32x32x32_NN (cuBLAS, sign matrix x product matrix) | 20.7% | 201 us |
| gemmSN_NN (cuBLAS small-N GEMV) | 12.2% | 119 us |
| signed_draws (our splitmix sign kernel) | 5.5% | 54 us |
| maxwell_sgemm_128x32_nt (cuBLAS) | 5.0% | 49 us |
| column_null_fused (our reduction kernel) | 0.8% | 8 us |
| cub DeviceReduce (two kernels) | 0.8% | 7.6 us |

The cuBLAS products are about 60% of the batch; our two kernels together are about 6%.

## Counters (nvprof --metrics)

| Kernel | achieved_occupancy | sm_efficiency | gld_efficiency | gst_efficiency | branch_efficiency | dram_read |
|---|---|---|---|---|---|---|
| signed_draws | 0.88 | 94.7% | 100% | 100% | 100% | 6.7 GB/s |
| column_null_fused | 0.21 | 73.1% | 51% | 12.5% | 97.6% | 1.8 GB/s |

## Reading

- signed_draws is fine: coalesced, full occupancy, not memory-bound at 6.7 GB/s. Its time is 54 us for 400k sign writes.
- column_null_fused has low occupancy because only the gated forms (about 17) use the 256-thread block; gst 12.5% is the single-thread
  writes of `max_gains[j]` and `omnibus[j]`. Its whole time is 8 us, so tuning it does not change the wall.
- The product step is the target. sgemm_32x32x32 does about 11 MFLOP in 201 us (about 55 GFLOPS against roughly 2 TFLOPS fp32 peak):
  the matrix is narrow (about 28 columns), so the GEMM is badly shaped for this card.

## Next

Optimize the product step (fused sign generation x products, or a shape-matched batched product) before any KTC sweep.
`draw_products_fused` was measured slower earlier (PRODUCTS_FUSED = False); re-measure it with the counters above before deciding.

## Product step: alternatives measured (same host, same inputs)

- Split-K by batched cuBLAS matmul (S segments of K, then a sum): slower than the single GEMM (239 us against 380 to 636 us), and the
  float32 sum differs by about 3e-4. Rejected.
- `draw_products_fused` (sign generation inside the product kernel, `PRODUCTS_FUSED = True`) against the GEMM path, full
  `column_draw_stats_dev` draw, median of 25 repeats: k=40 0.463 ms against 0.508 ms; k=64 0.552 ms against 0.507 ms. Within the
  noise (about 10%), so the default stays `PRODUCTS_FUSED = False`. Values agree to 6e-10 (float32 rounding).
- `draw_products_fused` counters (k=40, one call): achieved occupancy 49%, SM efficiency 96.5%, gld 100%, shared efficiency 89.8%,
  DRAM read 4.0 GB/s, L2 read 52.6 GB/s. The rows of WT come from L2, not DRAM, so the traffic is not the DRAM limit.

## Working hypothesis for the next kernel (to be measured, not yet built)

Each block reads its segment of WT once per gated row inside its loop over the draws it serves: about 37 MB of L2 reads per call at
k=40. A block that keeps the WT segment in shared memory and serves several draws would cut those reads by the number of draws per block.
The shared-memory budget (rows x segment x 4 bytes against 48 KB) limits the segment length, so the tile size has to be chosen from the
measured occupancy, not assumed.

## Multi-draw product kernel: measured and not adopted

A kernel that serves MULTI_D = 4 draws per block (the WT row read once for four draws, cutting its reads four-fold) gives values
within float32 rounding of the GEMM (max abs 2e-5 on a scale of 17 to 22). Its time against the GEMM product step:

| draws k | segments S | multi kernel ms | GEMM products ms |
|---|---|---|---|
| 40 | 10 | 0.260 | 0.242 |
| 40 | 20 | 0.193 | 0.242 |
| 40 | 40 | 0.280 | 0.242 |
| 40 | 80 | 0.494 | 0.242 |
| 64 | 10 | 0.389 | 0.244 |
| 64 | 20 | 0.286 | 0.264 |

It wins only at one segment count and one batch size, and the read reduction did not move the time, so the limit is not the WT reads.
Not adopted. The GEMM product step is kept. Keeping this kernel as a version would need a KTC axis for the segment count, which
does not pay for a gain under 20%.

## KTC sweep for the column null backend (after the profile above)

Device against host, one batch of draws including setup, on this card (`_column_null_ktc._make_draw_inputs`):

| n_samples | rows | host ms | device ms |
|---|---|---|---|
| 280000 | 10000 | 41.5 | 2.8 |
| 1000000 | 35714 | 150.6 | 6.0 |

`kernel_tuning_cache refresh fe_credit_column_null_backend` persisted 8 regions: host at n_samples 14000, device at 56000 and above.
The end-to-end selection check with the chooser deciding (no forced side) is the gate before the result is kept.

## End-to-end check of the KTC choice (production-style 10000x5 fit, three seeds after warm-up)

| path | fit seconds (median of 3) |
|---|---|
| KTC chooses the device for the column draws | 4.31 |
| forced host | 4.25 |

No wall gain (the difference is within the run-to-run noise, and the sign is against the device). The draw batch is about 0.5 ms on
the device against the whole fit at about 4.2 s, so the draws are not the wall. The KTC entry was cleared again; the device stays
available through `MLFRAME_CREDIT_COLUMN_DEVICE`, and the host is the choice on this machine until a wall gain is measured.
