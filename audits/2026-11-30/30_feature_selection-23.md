# Audit 30: feature_selection-23 (read-only)

Scope: manifest 30_feature_selection-23 (55 files) at master c7cba51dc. Coverage was partial and targeted: I read in full the chance-correction veto, GPU block-size lookup, holdout split, calibrator, and the exception-handling, RNG and swallowed-error sites of screen.py, stability.py, hetero_vote.py, importance.py, pre_screen.py (both), and the shap_proxied methods, fit_steps and explain modules. I only pattern-scanned the remaining files (including the _benchmarks files), so absence of a finding there is not a clean bill.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 30-F1 | P2 | src/mlframe/feature_selection/shap_proxied_fs/_shap_proxy_cluster_su_chance.py:172 | resource | `veto_chance_edges` allocates `orders = np.empty((major.size, n), int32)`, one full n-row permutation per distinct "a" column of the flagged edges. Memory scales with major columns x n. `_score_edges` also allocates `scratch` and `shuf` (n each) per edge. | 400 high-cardinality columns with flagged edges at n=556k gives about 0.9 GB for `orders` alone, plus per-thread scratch. Possible MemoryError or swap on the large-n case the module targets. | Process majors in chunks, or build each order inside the prange body per distinct major. Cap chunk memory with the budget helper. |
| 30-F2 | P3 | src/mlframe/feature_selection/shap_proxied_fs/_shap_proxy_calibrate.py:157 | correctness (doc drift) | `_ranks_non_inverting` accepts any `rho >= 0.0`, yet the module docstring and `fit_proxy_corrector` claim the corrector "can never do worse than the raw proxy ordering". An in-sample rho of 0.01 keeps a near-random reorder. The in-sample caveat is documented, but the module docstring guarantee is still stronger than the code. | Ridge fit on 12 anchors yields rho=0.02 on those anchors. The corrector is kept and re-ranks candidates almost arbitrarily. | Require a margin (e.g. rho >= 0.5) or soften the docstring. |
| 30-F3 | P3 | src/mlframe/feature_selection/shap_proxied_fs/_shap_proxied_methods.py:213 | correctness | `_to_pandas` does `arr.shape[1]` after `np.asarray(X)`, so a 1-D array or list raises a bare IndexError. The same method gives synthetic names for 2-D input but no clear error. | `fit(np.arange(10), y)` raises `IndexError: tuple index out of range`. | Validate `arr.ndim == 2` and raise a ValueError with a clear message. |
| 30-F4 | P3 | src/mlframe/feature_selection/pre_screen.py:130 | silent fallback | When polars `var()` raises, `var_val=None` leads to the column being added to `drops` as constant (line 133). The failure is logged (throttled) but the column is dropped as "constant". | A polars column dtype whose `var()` raises (e.g. an unsupported numeric-like dtype) is silently removed from the feature set. | Keep the column on failure (`continue`) rather than dropping it. |

## Checked, no finding
- _shap_proxy_cluster_su_chance.py: xorshift permutation seeding is deterministic per edge (seed, e), and the Fisher-Yates loop bounds are correct. The `_mi_grouped` accumulation order matches the documented key order. The scope and no-evidence logic is consistent with the docstring.
- _gpu_block_size.py: the tuning-cache lookup is bounded to 1..1024 and falls back to the default on narrow exceptions. Sound.
- _shap_proxied_holdout.py: seeded and stratified; `_search_cv_policy` is set on both paths.
- _shap_proxy_calibrate.py: finite masking, standardisation guard for zero std, stable argsort, and the contiguous-transpose redundancy helper are correct.
- filters/screen.py `_preserve_global_numpy_rng_state_unlocked`: snapshot/restore is unconditional, the numba seed is masked to 63 bits, and the cupy restore is guarded.
- filters/stability.py: failed bootstrap draws are logged and excluded, not swallowed silently.
- hetero_vote.py: `_cv_skill` uses seeded StratifiedKFold or KFold and logs scoring failures at WARNING.
- importance.py: IPython display and figure-closing paths are consistent. Exceptions are logged at debug level for best-effort display only.
- No salted `hash()` and no unseeded global `np.random` use found in the non-benchmark files by pattern scan.

- 30-F1: FIXED. veto_chance_edges builds the row permutations in chunks under _ORDERS_BUDGET_BYTES=256MB. _score_edges takes edge_ids so the shuffle streams, and the verdicts, do not depend on chunking. Updated the existing identity test call to pass edge_ids. Tests: test_veto_chance_edges_is_independent_of_the_orders_budget

- 30-F2: FIXED. Softened the module docstring and the in-code comment in _shap_proxy_calibrate.py: the gate only rules out an inverted ordering on the fit anchors (rho>=0), no never-worse guarantee. Margin not imposed since that would change fallback behaviour for every caller. Tests: text only

- 30-F3: FIXED. ShapProxiedFS._to_pandas raises ValueError with a clear message for non-2-D input. Tests: tests/feature_selection/shap_proxied/test_shap_proxied_to_pandas_ndim.py

- 30-F4: FIXED. pre_screen polars branch: a var() exception now keeps the column (continue) instead of dropping it as constant; the genuine all-null None result still drops. No test (needs a polars dtype whose var() raises, not constructible portably). Tests: existing test_pre_screen_polars_counts_nan_like_pandas.py passes
