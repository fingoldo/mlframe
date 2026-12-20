# Audit 09: feature_selection-2 (read-only)

Scope: the 135 files in manifests/09_feature_selection-2.txt (benchmarks under feature_selection/_benchmarks), master c7cba51dc. Time-limited pass: the exception/seed/hash/output-path pattern scan covered all files; full line-by-line reading covered bench_per_tier_fs_cache, bench_perm_pvalue_addone, bench_per_fold_majority_accept, bench_rfecv_one_se_rule and parts of bench_rfecv_vs_sklearn and bench_poly_eval_backends. The remaining files were not read in full.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 09-F1 | P3 | src/mlframe/feature_selection/_benchmarks/bench_per_tier_fs_cache.py:79 | benchmark-validity | The "cheap-key cache" leg builds the same token every iteration (same X, params_hash, name), so after the first iteration it only times a dict lookup. It cannot show a saving or an invalidation risk. | The reported per_tier_cheapcache_total_s is about 0 by construction, so the "additional saving" figure only restates the refit time. | Vary the token across tiers (distinct tier names or columns), or drop the leg and state that it is analytic. |
| 09-F2 | P3 | src/mlframe/feature_selection/_benchmarks/bench_rfecv_one_se_rule.py:83 | resilience | Per-seed failures are swallowed (logged at debug plus a print) and `results` can end up empty. `df.groupby("rule")` then raises KeyError, and the JSON written is a partial result with no failure marker. | If every _eval raises (for example an RFECV API change), the bench crashes with a misleading KeyError. If some seeds fail, the "beats on k/N seeds" line silently mixes in the surviving seeds. | Record failures in the output and raise if `results` is empty. |
| 09-F3 | P3 | src/mlframe/feature_selection/_benchmarks/bench_perm_pvalue_addone.py:54 | global state | `_run_mode` and `_run_mode_pvalue` set os.environ["MLFRAME_MRMR_ADDONE_PVALUE"] and never restore it. | Calling `main()` from a test or notebook leaves the process in whichever mode ran last (the last call is the add-one mode "1"). Later MRMR work in that process is then affected. | Save and restore the variable in try/finally, or use a context manager. |

## Checked, no finding
- bench_per_fold_majority_accept.py: the harness is correct. The RNG is seeded and the profile is a plain loop.
- bench_perm_pvalue_addone.py: the discrete-frame generation and the gate-flip accounting are consistent. The `_results` directory is created with mkdir.
- bench_rfecv_vs_sklearn.py: the sklearn head-to-head fallback is logged and printed, and gives NaN scores, so it is not a silent failure.
- bench_poly_eval_backends.py: the optional cupy and numba.cuda imports fail safe.
- Scan of all files: no salted hash() on a persisted or cross-process path (the only use is in-process, in bench_per_tier_fs_cache). No unseeded global-RNG calls matched. The bench files that write into `_results` without mkdir (relaxmrmr_3d_score uses os.makedirs-style logic, supervised_fs_default, cat_fe_xor_demo) rely on the directory existing in the tree, which it does.

- 09-F1: FIXED. bench_per_tier_fs_cache.py: the cache leg now uses a distinct token per tier and runs two sweeps (all misses, then all hits), and records the hit count, so it times real token builds. Tests: benchmark script, no test

- 09-F2: FIXED. bench_rfecv_one_se_rule.py: failures logged at WARNING and recorded in the JSON output; RuntimeError when every run fails; a printed warning when only some fail. JSON is now {results, failures}. Tests: benchmark script, no test

- 09-F3: FIXED. bench_perm_pvalue_addone.py: new _addone_env context manager saves and restores MLFRAME_MRMR_ADDONE_PVALUE; both _run_mode functions use it. Tests: test_bench_helpers_edges.py
