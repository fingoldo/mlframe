# Credit null signs on the device: profile

Host: GTX 1050 Ti (Pascal, sm_61), cupy 13.6. Profiler: wall-clock with `cp.cuda.Stream.null.synchronize()` inside the timed region (nsys on this host needs an elevated shell for counters; the synchronized timing is the honest measure per CUDA.md section 6).

## Measurements (10000 rows, synchronized, 30 reps)

| k draws | device_signs (new RandomState each call) | randint alone, RandomState reused | host rng.choice + upload |
|---|---|---|---|
| 100 | 1.09 ms | 0.52 ms | 11.75 ms |
| 300 | 1.84 ms | 0.71 ms | 35.45 ms |

The device draw is 10 to 20 times cheaper than the host draw. Creating a RandomState per call costs about 0.6 ms of the 1.1 ms at k=100; it is kept because the seed changes per draw.

## Found and fixed

- A device refusal in `null_max_over_designs` fell through to a second host draw and a second device attempt on the same draw: 222 calls became 420. Now one route per draw; the count is 197 again.

## Where the wall is

The credit wall is in `_test_column` (about 14 s thread time in a 10000 x 5 fit), not in the sign draw (about 0.1 s of the maxima after the fix). Next lever: batch the per-form and per-partner checks of `_test_column`.

## Equivalence

Signs are +-1 i.i.d. on the card and on the host: same distribution, not the same values. Selection is compared, not bits: the strict composite pin, the F2 file and the credit suite (223) pass.

## `_test_column` breakdown (10000 x 5 fit, thread time, 2 fits)

| stage | calls | seconds |
|---|---|---|
| `_build_designs` (partner designs) | 74 | 7.75 |
| of which `_orthonormal_blocks` | 160 | 7.85 (summed over design builds on threads) |
| of which `_orthonormal_columns` (q0) | 160 | 4.85 |
| `oof_fold_gains_interaction` | 546 | 2.58 |
| `shortlist_forms` | 32 | 2.44 |
| `oof_squared_errors_interaction` | 185 | 1.60 |
| `identity_fold_mae` | 69 | 0.33 |

The batched small eigendecompositions (about 9 wide per form, 6 to 12 forms) stay on the host: LAPACK on a 20 x 20 Gram is 0.06 ms against 0.77 ms for cuSOLVER on this card (measured earlier), so a device batch is not a win for these shapes. The fold checks are about 2 s of thread time and share the same small solves.
