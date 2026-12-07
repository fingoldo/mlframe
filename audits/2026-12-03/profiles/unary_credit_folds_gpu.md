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

## After the optimization (same harness, counters with nvprof --metrics)

| kernel | occupancy before -> after | gld efficiency before -> after | shared efficiency before -> after |
|---|---|---|---|
| fold_errors | 0.06 -> 0.54 | 3.8% -> 99.7% | 0.8% -> 45% |
| fold_gram (float32 Gram) | 0.70 -> 0.68 | 67% -> 67% | 23% -> 21% |
| fold_solve | 0.44 -> 0.46 | 98% -> 83% | 13% -> 13% |
| fold_mae | 0.94 -> 0.94 | 25% -> 25% | 60% -> 60% |

Median wall per `fold_fits_dev` call: 1.90 ms (start) -> 1.52 ms (`fold_errors` rewrite) -> 0.89 ms (float32 Gram).

What changed and why:
- `fold_errors`: the 16-column tile load strided over rows; each block now copies its two contiguous row chunks with unit-stride threads.
  Same summation order as before (base columns, then block columns).
- Base-by-base block shared across designs: tried, measured no gain (1.55 ms). Threads of one output set leave whole warps idle only when a
  warp's outputs are all shared, which the layout does not give for p = 4, so the warp still runs. Reverted.
- Float32 Gram partials (`GRAM_FLOAT32`, default on; `MLFRAME_CREDIT_GRAM_F32=0` restores double): fold_gram FP64 arithmetic is replaced by
  FP32 (the card's FP32 rate is 32x the FP64 rate). The solve and errors stay double.
  Selection gate, continuous target (the credit path needs one; a binary target skips it), device fold path forced, 116 device fold calls per run:
  6 of 6 cases identical in the selected feature names (`D:/Temp/scratchpad/sel_credit_equiv.py`).
  Host-parity tests of the fold errors (rtol 1e-6/1e-7) pin the double Gram; the float32 Gram has its own test with a 1e-4 bound.

Not done: the Gram precision is a static default, not a KTC choice. The fold_gram launch shape (`gram_block`, `_ROW_SPLITS`) is not swept.
