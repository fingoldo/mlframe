# Profile: batched out-of-fold fold fits (`_unary_credit_folds_gpu.fold_fits_dev`)

Host: GTX 1050 Ti (Pascal, sm_61, 6 SMs), CUDA 12.8, nvprof with CUPTI on PATH, `MLFRAME_NVTX=0`.
Shape of the probe: n = 10000 rows, base p = 8, block w = 3 (K = 11 columns), F = 40 designs, folds = 5 (`OOF_FOLDS`).
The F = 40 count is an assumption for the shape of the 10000 x 5 fit, not read from a fit log.
Clocks and temperature: SM 1695 to 1721 MHz of 1911, GPU 65 to 76 C, no other GPU compute load of ours; the probe scripts are in `D:\Temp\exp`.

## Before: cupy chain (einsum, matmul, batched solve, predictions)

nvprof `--print-gpu-summary` of one call (total GPU time about 15.7 ms):

| kernel | share | time | calls |
|---|---|---|---|
| `cupy_copy__float64_float64` (materialised transposes of `Dr`, `Dr_t`) | 33.1 % | 5.20 ms | 14 |
| `gemmSN_NN_kernel` (cuBLAS batched, Gram or prediction) | 29.4 % | 4.60 ms | 1 |
| `gemmSN_NN_kernel` (second batched GEMM) | 9.6 % | 1.51 ms | 1 |
| `cupy_multiply` | 9.2 % | 1.44 ms | 4 |
| `CUDA memcpy DtoD` | 4.9 % | 0.78 ms | 2 |
| `cupy_sum` | 4.8 % | 0.75 ms | 3 |
| `gemv2T_kernel_val` | 2.7 % | 0.42 ms | 1 |
| other (subtract, absolute, cub segmented reduce, getrf, trsm) | about 4 % | about 0.6 ms | |

Per-kernel counters were not taken for this chain (the first pass was the summary only); the chain is replaced, so the counter table below starts from the fused kernels.
Timing (same process, median of 15, synchronized): 17.95 ms (chain).

## After: four fused RawKernels

`fold_gram` (grid designs x folds x row splits, one output per thread, shared-memory row chunks, double precision), `fold_solve` (training Gram = totals minus the fold's own, column scaling, ridge `_GRAM_RIDGE`, LU with partial pivoting, one block per design x fold), `fold_errors` (out-of-fold error of each row under its own fold model), `fold_mae` (fixed-order block reduction per fold). Kernel times from the final nvprof summary; counters from `--metrics` runs (one metric per run).

| kernel | time (nvprof) | achieved_occupancy | sm_efficiency | gld_efficiency | gst_efficiency | flop_dp_efficiency |
|---|---|---|---|---|---|---|
| `fold_gram` | 2.05 ms (78 %) | 0.72 | 97.6 % | 63.5 % | 39.6 % | 38 to 47 % |
| `fold_errors` | 0.28 ms (11 %) | 0.95 | 98.9 % | 29.3 % | 100 % | |
| `fold_solve` | 0.20 ms (8 %) | 0.49 | 90 % | 89.8 % | 23.2 % | |
| `fold_mae` | 0.09 ms (3 %) | 0.97 | 92 % | 25 % | 25 % | |

shared_efficiency of `fold_gram`: 19 to 26 percent (broadcast reads of the row values; not treated as the limit, see below).

Whole call timing (same process, median of 15): fused 2.89 ms against the chain 17.95 ms (6.2x) and against the host `fold_coefficients` loop 78.4 ms (27x, the host number is the solve part only; the host fold errors add to it).

## Iterations (what was measured, what was kept)

1. First fused version (one thread per output with a per-chunk decode, one block per design x fold): fold_gram 2.3 ms, fold_solve 0.72 ms (one thread solved, global reads serial), fold_errors 0.26 ms (gld 29 %). Total 3.6 ms.
2. Row splits (4) with per-thread register arrays of 17 outputs: fold_gram regressed to 49 ms. Counters: achieved occupancy 0.25, 122 registers per thread (the unrolled arrays). Reverted.
3. One output per thread (block sized to K(K+1)/2 + K, at most 1024): fold_gram back to 2.0 ms, occupancy 0.72. Kept.
4. Parallel reduction of the fold sums and parallel scaling and elimination in `fold_solve` (thread 0 keeps pivot search and back substitution): fold_solve 0.72 ms to 0.20 ms. Kept.
5. Coalesced tile staging of base and block rows in `fold_errors`: 0.51 ms, occupancy 0.48 (shared memory per block and the extra staging loops). Reverted to direct reads (0.28 ms).

## What is left and why

`fold_gram` is double-precision arithmetic bound on this card: 1/32 DP rate, 38 to 47 percent of the DP peak, about 31 million double multiply-adds per call at this shape. The rest is shared-memory load per multiply-add. The arithmetic is inherent to the Gram (each row contributes to K(K+1)/2 + K sums in every design); a float32 product would change the credit numerics and is not selection-equivalent, so it was not taken. Register blocking (two outputs per thread sharing one loaded column) is the next lever; not tried.

## Parity

`tests/feature_selection/fe/unary_credit/test_unary_credit_folds_gpu.py`: 3 passed (fold MAE against the host `fold_mae` for every form; squared errors against `oof_squared_errors_interaction`; the host path kept by the chooser). Same-shape agreement with the chain: max |mae difference| 2.2e-16, max |sqerr difference| 3.6e-15, identical ok flags.

## KTC gate

Not changed. `DEVICE_FALLBACK_ROWS` and the `credit_folds_backend` entry are untouched. The device call is now about 6x faster than the chain it replaced, but the fit-level A/B (device against host on the 10000 x 5 fit) was not re-run in this pass, so the gate's decision stays with the measured fit numbers.
