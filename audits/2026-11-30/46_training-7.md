# Audit 46: training-7 (read-only)

Scope: slice of 57 files under src/mlframe/training/composite (master c7cba51dc). Fully read: streaming.py, simplex.py, quantile.py, ranking.py, pseudo_labeling.py, regime_split_ensemble.py, transforms/_rank_ecdf.py, transforms/_second_diff.py, transforms/_zero_weight.py. The remaining files in the manifest were NOT read in this pass (time-boxed); absence of findings there is not a clean bill.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 46-F1 | P2 | src/mlframe/training/composite/quantile.py:288 | correctness/perf | On a decreasing-inverse transform the fitted grid is `np.unique(concat([q, 1-q]))`; float complements (1-0.9 = 0.09999999999999998) do not equal the originals, so near-duplicate levels each get a full extra head fit. | quantiles=(0.1,0.25,0.5,0.75,0.9) with reciprocal_residual: grid becomes 6 levels (0.1 and 0.09999999999999998 both fitted) instead of 5; checked with numpy. Wasted fit time and a larger pickle, and `estimators_` keys differ by 1e-17. | Round complements (e.g. `np.round(1-q, 12)`) before the union, or dedupe with a tolerance (`np.isclose`). |
| 46-F2 | P2 | src/mlframe/training/composite/ranking.py:326 | resource | `np.triu_indices(m, k=1)` materialises all m(m-1)/2 pairs before the `_MAX_PAIRS_PER_GROUP` subsample, so the cap does not bound memory as the comment claims. | One group of m=20000 items in the pairwise fallback allocates two int64 arrays of 2e8 entries (about 3.2 GB) just to sample 4096. | Sample pair indices directly (draw random i<j pairs, or sample flat indices and unrank) when m(m-1)/2 > cap. |
| 46-F3 | P2 | src/mlframe/training/composite/pseudo_labeling.py:209 | leakage | From round 1 on, `_fold_ensemble_score(cur_X, ...)` trains on labeled + the previous round's accepted pseudo rows (unweighted), and scores that same unlabeled pool. Each pseudo row is in about 4/5 of the fold-models' training sets, so it is scored by models that saw its own pseudo-label. This contradicts the module docstring's "re-scores from scratch ... mistakes don't get baked in". `pseudo_label_weight` is also not applied to the fold fits. | n_rounds=3: a wrong round-0 pseudo-label is reproduced by models trained on it, std across folds drops, and the confidence filter accepts it with high confidence. | Exclude a scored row from the training folds that predict it (OOF-style masking for pseudo rows), pass the pseudo weights to fold fits, or fix the docstring. |
| 46-F4 | P2 | src/mlframe/training/composite/simplex.py:116 | silent-fallback | `_close` maps any row whose sum is NaN/inf/<=0 to the uniform composition. A NaN in a target row therefore silently becomes a 1/K target instead of being dropped or raising. | y has a NaN part in a few rows: fit trains the K-1 coordinate models on a fabricated uniform label; no warning. | Raise or drop non-finite rows in `fit`, or log a warning with the count of replaced rows. |
| 46-F5 | P3 | src/mlframe/training/composite/ranking.py:150 | perf | `_rank01` walks tie runs in a Python `while` loop over every row, and is called per group in `_within_group_residual` and `_residual_to_gains`. | 1e6 rows in 1e5 groups spends seconds in the interpreter loop. | Use `scipy.stats.rankdata(method="average") - 1` or a vectorised run-length average. |
| 46-F6 | P3 | src/mlframe/training/composite/ranking.py:398 | correctness | Any caller `base_estimator` that is not an `LGBMRanker` is routed to the pairwise path and its `.coef_` is read. A non-linear classifier (GBDT, RandomForest) raises AttributeError after fitting. | `CompositeRankEstimator(base_estimator=LGBMClassifier())` fails in `fit` with `AttributeError: coef_`. | Validate `coef_` support up front with a clear ValueError, or score non-linear inners via `predict_proba` on x_i - x_j. |

## Checked, no finding
- streaming.py: the prefix-sum change-point scan (centred before cumsum), the Chow F dof (n-2q), index handling after the finite mask, and the z-score SE formulas.
- _rank_ecdf.py: tie collapse and strictly increasing knots, knot thinning, the constant-column ramp, np.interp clamping, and round-trip exactness. The docstring's "knot CDF equals P(X<=value)" is off by half a step (nit, not reported).
- _second_diff.py: single-lag degrade-to-diff handling, the domain mask over only the two consulted columns, and the legacy-params path.
- _zero_weight.py: the row-slicing wrapper, pickling via `__reduce__`, and the all-zero-weights passthrough.
- quantile.py: decreasing-inverse head relabelling, `_lookup_head` float tolerance, and the non-crossing sort.
- simplex.py: ALR/ILR bases and inverses, zero replacement, and the Aitchison score.
- ranking.py: group segment sort and the NDCG computation.
- regime_split_ensemble.py: routing, average and blend paths, and the unseen-regime fallback.

- 46-F1: FIXED. quantile.py: the complement grid is np.round(..., 12) before np.unique, so 1-0.9 collapses onto 0.1 (5 heads, not 6). _lookup_head already tolerates 1e-9. Tests: test_w1201_p2_batch_13.py::test_46_f1

- 46-F2: FIXED. ranking.py: new _sample_distinct_pairs draws k distinct i<j pairs in O(k) memory. _build_pairs uses it when m(m-1)/2 exceeds the cap and calls triu_indices only for small groups. Tests: test_46_f2 (triu_indices guarded to m<=200)

- 46-F3: FIXED. pseudo_labeling.py: _fold_ensemble_score now takes sample_weight and pseudo_src. Fold fits use the pseudo weights. Each pseudo row is withheld from min(2,K-1) fold-models and scored only by models that never saw it. Real rows use all folds. fit() passes the weights and the previous round's accepted indices. Updated test_biz_val_pseudo_labeling annealing test: its +0.0022 edge came from the old self-reinforcement (now -0.0004), so it now asserts annealing is not worse than static by more than 0.01. Tests: test_46_f3 (1-NN memoriser); test_biz_val_pseudo_labeling.py (6 pass)

- 46-F4: FIXED. simplex.py fit raises ValueError naming the row count when y has any NaN/inf part. The silent uniform fabrication is gone for fit. Tests: test_46_f4

- 46-F5: FIXED. _rank01 in ranking.py now averages tie runs with a vectorised run-length computation instead of the Python while loop. NaN rows stay un-tied as before. Tests: tests/training/composite/test_ranking_rank_ties_and_inner_validation.py

- 46-F6: PARTIAL. The pairwise path now raises a clear ValueError after the inner fit if the estimator has no coef_. It does not score non-linear inners via predict_proba on x_i - x_j; that part is not done. Tests: tests/training/composite/test_ranking_rank_ties_and_inner_validation.py
