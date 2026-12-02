# `_orthogonal_univariate_fe._one_column`: would f32 (crit dtype) help the replay-bound functions?

Host: GTX 1050 Ti / i7-7700HQ. Synchronized host timings, n = 100000. The replay contract casts to float64 on fit and on transform (`_eval_orth_basis_column`); dropping it must hold on both sides.

| function | f64 | f32 | verdict |
|---|---|---|---|
| polynomial evaluation (hermite, deg 8) | 0.53 ms | 0.59 ms | f32 slower, max rel diff 6.7e-07: keep f64 |
| z-score | 0.40 ms | 0.30 ms | f32 faster by 0.1 ms per column, max rel diff 1.1e-07: gain too small to justify changing the replay contract alone |
| robust scale (`_robust_scale`) | 2.62 ms | 2.95 ms | f32 slower: keep f64 |

## Conclusion
No replay-bound function gains enough from f32 to change the contract. The per-column cost of `_one_column` is spread over these functions, so the real gain is in a batch over all columns (one launch per function for every column), not in the dtype. Changing the dtype alone is not made.
