# unary credit folds GPU: nvprof GPU summary (2026-12-03, GTX 1050 Ti, sm_61)

Harness: `fold_fits_dev` on n = 10000, p = 4, w = 6, F = 20 designs, folds = OOF_FOLDS, 23 calls after 3 warm-up calls.
Wall per call (no profiler): median 1.90 ms, min 1.78 ms.

| kernel | share of GPU time | calls | avg | min | max |
|---|---|---|---|---|---|
| fold_gram | 56.87% | 23 | 1.094 ms | 1.027 ms | 1.573 ms |
| fold_errors | 31.71% | 23 | 0.610 ms | 0.569 ms | 1.161 ms |
| fold_solve | 4.81% | 23 | 92.5 us | 91.0 us | 94.4 us |
| fold_mae | 2.25% | 23 | 43.3 us | 30.8 us | 291.9 us |

Reading: `fold_gram` does each row once per design (n * K(K+1)/2 double FMAs, K = p + w = 10, 55 pairs + 10 right-hand side entries). The
GTX 1050 Ti runs FP64 at 1/32 of its FP32 rate, so this kernel is bounded by the double-precision arithmetic, not by memory. Lever, not yet
taken: the base-by-base block (p(p+1)/2 pairs) is identical across the F designs and could be computed once. Switching the Gram to float32
would change the numerics the solve depends on; that needs a selection-equivalence check first, not a unilateral change.

Not profiled yet: counter metrics (`achieved_occupancy`, `gld_efficiency`, `shared_efficiency`) for `fold_gram` and `fold_errors`; the
host here runs nvprof without elevated permission, so only the timing summary above is available.
