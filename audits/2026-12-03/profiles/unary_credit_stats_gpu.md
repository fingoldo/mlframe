# unary credit null draws (column_draw_stats_dev): nvprof GPU summary (2026-12-03, GTX 1050 Ti, sm_61)

Harness: `column_draw_stats_dev` on n = 10000, 28 candidate forms (12 gated), 18 calls after 3 warm-up. Wall median 2.82 ms (min 2.47 ms).

| activity | share of GPU time | calls | avg |
|---|---|---|---|
| gemmSN_NN_kernel (cuBLAS, float32, first product) | 31.9% | 18 | 137 us |
| gemmSN_NN_kernel (cuBLAS, second product) | 18.0% | 18 | 77 us |
| memcpy HtoD | 32.3% | 126 | 20 us |
| cupy copy (float32) | 11.4% | 126 | 7 us |
| cupy multiply | 5.2% | 36 | 11 us |
| cub DeviceReduce (sum) | 1.0% | 36 | 2 us |

Reading: `signed_draws` and `column_null_fused` do not appear. The default path of `column_draw_stats_dev` is the cuBLAS chain, because the
device threshold of the draw kernels sits above the shapes of the 10000 x 5 fit (the comment at the threshold says so, until a KTC sweep
measures the crossover). So the fused kernels are not on the fit's default path, and this profile is what runs there.
The levers on this path are the seven uploads per call (one batched upload would cut the per-call transfer overhead) and the two cuBLAS
products (their occupancy is 0.12, a tall-skinny GEMM). Neither is changed here; the fused kernels need the KTC crossover sweep before they
run on a real fit.
