# Cluster 19 "preprocessing" read-only audit

Scope: the 30 files in `audits/2026-11-20/manifests/19_preprocessing.txt`, all under `src/mlframe/preprocessing/_benchmarks/` (worktree at master dd0284ce9). Every listed file was read in full. Callers and definitions in `src/mlframe/preprocessing/*.py` and `src/mlframe/_bench_*_shared.py` were checked by grep and targeted reads, not audited.

No P0 or P1 findings. Every file in scope is a benchmark or profiling harness, so none sits on a default production path. The findings are about whether the benches measure what they claim, plus duplication and nits.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 19-F1 | P2 | `_benchmarks/bench_unseen_category_imputer.py:21`, `:27-28`, `:47-55`; `unseen_category_imputer.py:72` (`min_count=1` default), `:130` (`unreliable_mask = ~df[col].isin(known)`) | benchmark validity | Train and test frames are drawn from the same category list (`[*cats, "__unseen__"]`). With `min_count=1`, every test category is in `known`, so `unreliable_mask` is all False and the fallback branch (`unseen_category_imputer.py:~148`+) never runs. The `track_fallback_stats` "near-free" check at lines 47-55 therefore times only the zero-fallback path. | The bench reports fallback-imputation timing and overhead that never includes a fallback. A regression in the nearest/mode replacement code would not move this benchmark. | Build the test frame with a fraction of rows whose categories are absent from train (e.g. a disjoint `unseen_*` pool), and assert `fallback_stats_` is non-zero in the bench. |
| 19-F2 | P2 | `_benchmarks/bench_rareval_merge_iter101.py:1-3` (docstring), `:17-24` (main) | benchmark validity | The docstring states "NEW 13.5x faster on the merge step, full-frame bit-identical". The script has no OLD path, no identity assertion, and only one timed run of `analyse_and_clean_features`. It prints a hash, which is not compared against anything in the file. | The 13.5x claim cannot be reproduced from this file, so a later change to the merge step cannot be checked against it. | Add the OLD implementation as an A/B side with an identity assert, as the other `bench_*` files do, or move the recorded result to the change log and drop the claim from the docstring. |
| 19-F3 | P2 | `_benchmarks/bench_nunique74.py:14-30` (`_count_distinct_float`), `:33-44` (`get_nunique_new`); production `cleaning.py:358-381` | duplication / bench measures a copy | The "NEW" side is a private copy of the production `_get_nunique` fast path, with its own njit kernel. It does not call `cleaning._get_nunique`, so a change to the shipped code leaves this bench measuring stale code. The copy also diverges on edge inputs. `skip_vals=()` raises `IndexError` at line 42 (`skip_vals[0]`), while production treats an empty tuple as no skip. Three or more skip values are silently truncated at lines 42-43, while production raises `ValueError`. | `get_nunique_new(a, ())` raises `IndexError` where `cleaning._get_nunique(a, skip_vals=())` returns the count. `get_nunique_new(a, (0.0, 1.0, 2.0))` counts with only two skips applied, without any error. | Time `mlframe.preprocessing.cleaning._get_nunique` directly, as `bench_paired74.py` already does, and delete the local kernel. |
| 19-F4 | P3 | `_benchmarks/check74.py:7-17` | duplication | `OLD` re-implements `get_nunique_old` from `_benchmarks/_nunique_bench_shared.py:11-24`. That module's docstring says the copies were consolidated there specifically to stop drift, and `bench_paired74.py` and `bench_nunique74.py` already import from it. | None today (the two bodies match). The duplicated copy can drift from the shared reference without any test noticing. | `from mlframe.preprocessing._benchmarks._nunique_bench_shared import get_nunique_old as OLD`. |
| 19-F5 | P3 | `_benchmarks/bench_sibling_group_cold_start_fill.py:21-22` | benchmark validity | `order_vals` and `group_ids` are the same array (`np.repeat(np.arange(n_groups), rows_per_group)`). The "order" column therefore carries no ordering information beyond the group id, and the bench never exercises a distinct ordering. | none, perf / representativeness only | Use an independent order, e.g. `order_vals = np.tile(np.arange(rows_per_group), n_groups)`. |
| 19-F6 | P3 | `_benchmarks/bench_nanminmax_serial_gate.py:16`, `:19`, `:37` | reproducibility | Inputs come from the unseeded global `np.random.rand`, and the identity check and timing grid draw from it again. Crossover measurements will vary between runs. | none, perf / reproducibility only | Use `np.random.default_rng(0)` and pass the generator through. |
| 19-F7 | P3 | `_benchmarks/bench_e2e74.py:2` (docstring), `:10` (`__main__`) | API/contract | The docstring says `python bench_e2e74.py old|new`, but the script never reads `sys.argv`. The OLD/NEW comparison has to be done by checking out HEAD by hand, and the script does not say so. | A user runs the documented command, gets a single timing with no label, and mistakes it for the requested A/B. | Either implement the argument, or change the docstring to say the comparison needs a manual `git` checkout. |
| 19-F8 | P3 | `_benchmarks/bench_prof74.py:10-16`, `_benchmarks/bench_e2e74.py:13-19`, `_benchmarks/bench_paired74.py:19-25` | duplication | The same five-column synthetic dict (`cont`, `cont2`, `frac`, `intlike`, `wide`) is copied three times. The three copies are the same only by convention, so a change to one leaves the others measuring different data. | none, maintainability only | Move the generator into `_benchmarks/_nunique_bench_shared.py` or a new shared helper and import it. |
| 19-F9 | P3 | `_benchmarks/bench_rareval_merge_iter101.py:20` | API/contract | `verbose=cast(Any, 0)` passes an int where the parameter is `bool`. The `cast` hides a type mismatch that mypy would otherwise report. | none | Pass `verbose=False`. |

## Checked, no finding

- `bench_update_sub_df_col_copy_elimination.py:30-38`: the OLD reproduction copies `sub_df` before writing `col` (line 33), and `col` is present, so the caller's frame is not mutated across the repeated calls. The identity assert at line 75 is sound.
- `bench_cleaning_cpx18_cpx19.py:36-37`, `:47-50`, `:74-83`: the NaN handling in the masks and the `np.unique` NaN collapse are consistent between OLD and NEW sides, and the identity asserts cover both paths.
- `bench_cb_prep_null_scan_iter120.py:40-64`: the OLD and NEW loops emit the same expressions for every dtype. Gating on dtype membership before `is_null().any()` changes only the work done, not the output, so the "bit-identical" claim holds.
- `bench_count_outofranges99.py:28-39`, `:52-60`: the serial njit reference and the parallel `count_num_outofranges` (`outliers.py:109`) are compared with `np.array_equal` on the same bounds, so the speedup comparison is like for like.
- `bench_outlier_detector_zoo.py:37`: `-decision_function` is the outlier score for IsolationForest, which is the sign convention `select_outlier_threshold` expects.
- Signature check: every public function and keyword that the benches call exists in `src/mlframe/preprocessing/*.py` with the matching parameter name, including the `_get_span_fence_njit` and `_get_count_distinct_njit` re-exports in `cleaning.py:56-88`. No bench is expected to fail at import or call time. This was checked by grep only, not by running them.
- `outliers.py:198,230`: the 20,000-element serial/parallel gate is present as the `bench_nanminmax_serial_gate.py` docstring describes.

## Not covered

- Tests for these public functions were not audited. Test-coverage gaps were not assessed, so this report makes no claim about them.
- The benchmark scripts were not executed (read-only, no pytest, no runs).
- Numerical behaviour of the production modules under `preprocessing/` (outside the `_benchmarks` manifest) was not audited. Only the call sites and signatures the benches depend on were checked.


## Dispositions


- 19-F1: FIXED. The test frame now draws from extra categories the train frame never saw (train draws only cat_i), and fallback_rate() is checked above zero before timing, so the fallback branch is in the timings. Test: test_unseen_imputer_bench_hits_the_fallback_branch.

- 19-F2: DOCUMENTED. The 13.5x claim is now labelled as a recorded result NOT reproducible from this file (no OLD side); the script times only the current code. Test: test_shared_column_generator_replaces_the_copies.

- 19-F3: FIXED. bench_nunique74 calls the shipped cleaning._get_nunique; the private njit copy with the IndexError / silent truncation divergences is deleted. Test: test_nunique_bench_measures_the_shipped_function.

- 19-F4: FIXED. check74 imports get_nunique_old from the shared module instead of re-implementing it.

- 19-F5: FIXED. order_vals is np.tile(arange(rows_per_group), n_groups), independent of the group id. Test: test_sibling_order_is_independent_of_the_group_id.

- 19-F6: FIXED. bench_nanminmax_serial_gate draws from default_rng(0). Test: test_nanminmax_bench_is_seeded.

- 19-F7: FIXED. bench_e2e74 docstring now says the script takes no argument and an OLD/NEW comparison needs a manual git checkout.

- 19-F8: FIXED. make_nunique_columns in _nunique_bench_shared is the one generator used by bench_e2e74, bench_paired74 and prof74. Test: test_shared_column_generator_replaces_the_copies.

- 19-F9: FIXED. verbose=False instead of cast(Any, 0).
