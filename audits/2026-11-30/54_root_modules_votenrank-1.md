# Audit 54: root_modules_votenrank-1 (read-only)

Scope: all 39 files of manifest 54 (version.py, votenrank package incl. leaderboard/, all _benchmarks/ scripts) were read in full, at master commit c7cba51dc. Callers were checked with Grep and the `knn_search` helper was opened to confirm its distance semantics. Thin or already-guarded code is listed under "Checked, no finding".

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 54-F1 | P2 | src/mlframe/votenrank/utils.py:28 (also :51, stability_exp.py:82, :93) | correctness | `rank_all` renders cells as `"{score:.2f}: {model}"`, and the parsers recover the model with `x.split(":")[1].strip()`. A model name containing ":" is truncated at its own colon. | A leaderboard with model `"org:model"` gives cell `"1.00: org:model"`, parsed as `"org"`. `kendall_tau` then raises KeyError in `am_codes[label]`, `agreement_rate` silently under-counts overlap, and `spearman_exp` reindexes to NaN. `data_processing.py` already renames `"BERT: 24-layers..."` to dodge this. | Parse with `x.split(": ", 1)[1]` (or `partition`), or build the labels from a structured frame instead of re-parsing strings. |
| 54-F2 | P2 | src/mlframe/votenrank/shapley_blend.py:40 | performance | `_default_score_fn` calls `np.unique(y)` (an O(n log n) sort) on every score evaluation. It runs `n_permutations * n_models` times per call (200 x n_models by default), on top of the AUC sort the docstring says it optimised. | n_rows=20000, 20 models, 200 permutations is 4000 extra sorts of y. The result is the same every call, since y is fixed. | Decide binary-vs-continuous once in `shapley_model_values` (the `_card` check already computes it) and bind a closure or `functools.partial`. This also avoids the metric silently switching to RMSE if a subsample happens to contain one class. |
| 54-F3 | P3 | src/mlframe/votenrank/utils.py:107 | reproducibility | `tracker_cols = list(set(...))` takes a set of strings, so the column order of the returned `tracker_res` depends on PYTHONHASHSEED. | Two runs on identical logs return columns in different orders, which breaks positional consumers and diffs. | `list(dict.fromkeys(...))` or `sorted(set(...))`. |
| 54-F4 | P3 | src/mlframe/votenrank/stability_exp.py:51 | correctness | `nan_number = round(frac * lb.table.count().sum())` is the share of non-NaN cells. `rng.choice` then draws from ALL cells, including cells that are already NaN. | On an already partial table, fewer than the requested fraction of new NaNs is injected, so the x-axis ("Missing values %") is mislabelled. The clean reference ranking is also recomputed identically in every repeat (line 33). | Draw from `np.flatnonzero(~isna)` positions and hoist `clean_ranks` out of the repeat loop. |
| 54-F5 | P3 | src/mlframe/votenrank/stability_exp.py:172 | correctness | `create_exp_pic` hardcodes `plt.xticks(range(0, 21, 5))` and `ci=100`, whatever `exp_range` is. | An `exp_range` in fractions (0..0.2, as `spearman_exp` expects) or beyond 20 gives wrong tick labels. `ci` is deprecated in recent seaborn. | Derive ticks from `exp_range` and use `errorbar=("ci", 100)`. |
| 54-F6 | P3 | src/mlframe/votenrank/hill_climb.py:132 | doc drift | The docstring says `history` has length equal to the number of accepted additions. The code seeds `history = [single_score]`, so its length is `len(selected)`, i.e. additions plus the seed. | A caller that indexes `history[-1]` as "last addition" or computes `len(history)-1`-style gains is off by one against the docs. | Reword to "one entry per selected model including the seed". |
| 54-F7 | P3 | src/mlframe/votenrank/adversarial_stochastic_blend.py:73 | correctness | `compute_test_likeness` calls `cross_val_predict(cv=int)` on `concat(train, test)` without shuffling. `StratifiedKFold` without shuffle takes contiguous chunks of each class. | With time-ordered train rows, each fold holds out a contiguous time block. The discriminator is scored on rows adjacent in time to none of its training data, which skews test-likeness (and the diagnostic AUC) compared with shuffled adversarial validation. | Pass `cv=StratifiedKFold(cv, shuffle=True, random_state=random_state)`. |
| 54-F8 | P3 | src/mlframe/votenrank/leaderboard/_rules.py:183 | correctness | The geometric mean requires all cells `> 0`, including columns whose weight is 0 (e.g. the diagnostic AX column that `preprocess_glue` zero-weights). Those columns can never affect `gmean(weights=...)` but still make it raise. | A GLUE table with `AX` weight 0 and a zero or negative AX cell makes `mean_ranking("geometric")` and the default `elect_all` raise. | Check positivity only over columns with `weights > 0`. |
| 54-F9 | P3 | src/mlframe/votenrank/constrained_weight_blend.py:671 | correctness | `selected_indices` and `n_nonzero` use `best_weights > 0.0`. After SLSQP, clipping and renormalising, pruned models usually keep weights like 1e-17, not exactly 0. | `n_nonzero` reports n_models for a dense solve even when most weights are numerically zero, and `adversarial_stochastic_blend` and others read `selected_indices` as "used" models. | Threshold at about 1e-8 (or round tiny weights to 0 and renormalise). |
| 54-F10 | P3 | src/mlframe/votenrank/_benchmarks/profile_shapley_blend.py:55 | benchmark | The comment says `bench_cprofile` profiles the "largest grid point (unsampled)". The call uses the default `score_subsample=20000` and `n_rows=50000`, so it is subsampled to 20000 rows. In `bench_wall_grid`, the (7, 4000) row with `score_subsample=5000` does not subsample either. | The profile and the "None vs 5000" timing grid do not show the unbounded AUC-sort cost they claim to. | Pass `score_subsample=None` in `bench_cprofile`, and use a subsample smaller than n_rows in the small grid cell. |
| 54-F11 | P3 | src/mlframe/votenrank/_benchmarks/bench_rank_splice.py:34 | doc drift | The comment says the soft path does "one extra argsort(argsort(...)) pass". `rank_splice._ranks` now uses a single argsort plus scatter. | Misleads a reader interpreting the profile. | Update the comment. |
| 54-F12 | P3 | src/mlframe/votenrank/_benchmarks/bench_adversarial_stochastic_blend.py:36 | benchmark | The "diagnostics" workload passes `discriminator_auc=0.72` with `fallback_to_uniform_if_untrustworthy=True`. 0.72 is trusted (margin 0.22 >= 0.05), so the fallback branch is never exercised. | The bench claims to measure the cost of the fallback path but only measures `track_convergence`. | Add an untrustworthy AUC (e.g. 0.52) case. |
| 54-F13 | P3 | src/mlframe/votenrank/confidence_gated_blend.py:412 | silent fallback | An unrecognised `force_backend` string (typo such as "numba") is not validated. It silently skips every backend branch and runs numpy. | `force_backend="njit_paralel"` runs numpy with no warning, so a benchmark or config believes it measured another backend. | Raise `ValueError` when `force_backend` is not in the valid set. |

## Checked, no finding
- version.py and `votenrank/__init__.py`: lazy PEP 562 exports and the eager binding of the five names that collide with submodule names are consistent. `__all__` is derived from the same dict.
- `hill_climb.py`: shape validation, tie and tolerance logic, bag averaging and RNG seeding are sound. The warning for identical bags is present.
- `rank_splice.py`: stable ranks, multiset preservation, mask and shape checks and the `blend_weight` bounds are correct.
- `leaderboard_impl.py`, `_rules.py`, `_cw.py`, `settings.py`: the majority graph orientation, Copeland variants, the minimax sign convention, Baldwin and threshold loops, and the partial-table guards and `PARTIAL_METHODS` filtering are consistent. The ordered (non-set) method filtering is reproducible, and the partition checks, the weight-key validation and the LP margin sign were verified.
- `data_processing.py`: copies before mutation, NaN-safe splitting and the roster check are sound.
- `fairness_computation.py`: masks skip CLS and SEP, the scores are comparable within a scorer, and the ICAT formula is correct. It is CUDA-only as documented.
- `iia_exp.py`: the per-repetition `default_rng(i)` makes it deterministic, and the 3-model minimum is enforced.
- `constrained_weight_blend.py`, `geometric_weight_blend.py` and `dual_optimizer_blend.py`: simplex handling, the non-finite-loss raise, the seeds, and the coordinate-descent and Optuna normalisation are correct.
- `correlation_diversity_ablation.py`: the O(n) with/without trick and NaN-correlation handling are correct.
- `confidence_gated_blend.py`, `_confidence_gated_blend_ktc_dispatch.py`: kernel equivalence, shape checks, the calibration-leak warning, and the KTC failure warning with fallback are fine.
- `knn_fallback_predictor.py` and `similarity_blend.py`: the `knn_search` return contract (Euclidean distances, k capped at n) was verified. The degenerate-softmax fallback is correct.
- `rank_percentile_stacking.py`: the test-percentile offset and the clamping are consistent with the OOF scale.
- `shapley_blend.py`: the permutation estimator, the empty-coalition baseline, the documented stderr proxy and the degenerate fallback are consistent.
- Benchmarks `_bench_shared`, constrained, correlation, dual, geometric, hill_climb, knn, minimax, rank_percentile and similarity: each exercises the code it names. The minimax identity check compares against the shipped `Leaderboard`.

- 54-F1: FIXED. The parsers in votenrank/utils.py (2 sites) and stability_exp.py (2 sites) now use x.partition(':')[2].strip(), so a model name containing ':' is kept whole. Tests: tests/test_w1201_p2_batch_15.py

- 54-F2: FIXED. shapley_model_values decides binary vs continuous once and binds it with functools.partial(_default_score_fn, binary=...). _default_score_fn takes an optional binary argument. The separate default at shapley_blend.py:236 (kwargs.get('score_fn') or _default_score_fn) was left on the old per-call check. Tests: tests/test_w1201_p2_batch_15.py

- 54-F3: FIXED. utils.py: list(set()) replaced by list(dict.fromkeys()) for deterministic column order.

- 54-F4: FIXED. stability_exp.py: NaNs drawn only from non-NaN cell positions (fraction of non-NaN cells); clean_ranks hoisted out of the repeat loop.

- 54-F5: FIXED. stability_exp.py create_exp_pic: xticks derived from exp_range via linspace; ci=100 replaced by errorbar=('ci',100). Existing stability tests pass.

- 54-F6: FIXED. hill_climb.py docstring: history has one entry per selected model including the seed.

- 54-F7: FIXED. adversarial_stochastic_blend.py: cross_val_predict now uses StratifiedKFold(cv, shuffle=True, random_state). Existing adversarial tests pass.

- 54-F8: FIXED. leaderboard/_rules.py: zero-weight columns dropped before geometric domain checks and gmean. Tests: tests/votenrank/test_votenrank_small_fixes.py

- 54-F9: FIXED. constrained_weight_blend.py: selected_indices/n_nonzero threshold 1e-8 (weights themselves unchanged). Tests: tests/votenrank/test_votenrank_small_fixes.py

- 54-F10: FIXED. profile_shapley_blend.py: bench_cprofile passes score_subsample=None; small grid cell uses subsample 2000 < 4000 rows.

- 54-F11: FIXED. bench_rank_splice.py comment updated to argsort + scatter pass.

- 54-F12: FIXED. bench_adversarial_stochastic_blend.py: _run_with_diagnostics takes discriminator_auc; added a 0.52 fallback workload.

- 54-F13: FIXED. confidence_gated_blend.py: ValueError on unknown force_backend, validated at function top (before small-n early return). Tests: tests/votenrank/test_votenrank_small_fixes.py
