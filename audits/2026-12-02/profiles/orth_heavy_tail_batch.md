# Heavy-tail gate of `_orthogonal_univariate_fe._one_column`: batched device route

Host: GTX 1050 Ti (Pascal, sm_61). Timing synchronized (CUDA.md section 6). Equivalence is the decision (True/False of the gap test), not bits (selection-equivalent).

## Decision equivalence
- Device gap reduction (median and MAD on the host, the bulk/outer reductions on the card): 60 of 60 columns agree with the numpy reference, spike-contaminated and clean heavy-tail columns both.

## Timing
| route | per column (n = 54024) |
|---|---|
| numpy reference (`_detect_heavy_tail_numpy`) | 2.41 ms |
| device gap, median on host | 2.41 ms (no gain) |
| device gap, median on card (`cp.median`) | 3.66 ms (slower: full sort) |

| batch of 100 columns (n = 54024) | time |
|---|---|
| device batched median and MAD (`cp.median` axis=1) | 97 ms |
| host per-column `np.median` | 149 ms |

## Conclusion
A batch of all columns is about 1.5 times faster than the per-column host route, and a per-column device route is not. The gain for the real fit is about 0.15 s of 100000 x 100 (heavy-tail share 0.43 s). It is not connected to the fit: the per-column call sequence and the replay contract (float64 bit-identity of the basis axis, see `_orthogonal_univariate_fe/__init__.py`) must be checked end to end first. The rest of `_one_column` (polynomial evaluation, robust scaling, Fourier legs, z-score) is unchanged.
