# Audit 08: feature_selection-1 (read-only)

Scope: manifest of 126 files (feature_selection top-level helpers and `_benchmarks/`), master c7cba51dc. Time-boxed: I read in full `_append_columns.py`, `_bench_timing_shared.py`, `_aggregate.py`, the tee/stage helpers in `_bench_shared.py`, `bench_eng_base_set_cache.py`, `bench_argsort_batch.py`, `bench_joint_count_dtype.py` (head) and `bench_ks_stability.py`. I only pattern-scanned the remaining benchmark scripts (exception handlers, seeding, hash()). I did not read them in full. They are manual scripts that no production path imports.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 08-F1 | P3 | src/mlframe/feature_selection/_benchmarks/_aggregate.py:68 | dead-code | `if bef and aft:` is always true here, because the `not (bef and aft)` branch above returns. | None at runtime. The redundant nesting hides that the missing-capture case returns `[]` with only a log warning, so `main` prints no version warning on stderr. | Drop the redundant `if`. Return the skip message in the warnings list so it reaches stderr. |
| 08-F2 | P3 | src/mlframe/feature_selection/_benchmarks/_aggregate.py:86 | correctness | The default `REGRESSION_THRESHOLD = 1.0` fails the run (exit 1) on any speedup below 1.0. Wall-time medians jitter by a few percent. `aw == 0` gives inf, and `bw == 0` with `aw > 0` gives 0.0. | Two captures of the same code with a 0.98x scenario make the diff tool exit 1 and report a "regression". | Default to a noise margin such as 0.9, or compare against the captured spread. |
| 08-F3 | P3 | src/mlframe/feature_selection/_benchmarks/bench_ks_stability.py:33 | benchmark | The first timed `_run(20_000, 20)` call includes import and first-call warmup (scipy KS and any numba JIT). The later calls do not. | The 20k-row timing is inflated relative to the 200k-row timing, so the printed scaling is misleading. | Do one untimed warm call before the timed loop. |
| 08-F4 | P3 | src/mlframe/feature_selection/_benchmarks/_bench_shared.py:~295 | correctness | `print_stage_table` divides by `total` with no zero guard. | `total == 0.0` (a skipped or stubbed run) raises ZeroDivisionError. | Guard with `total or 1.0`. |

## Checked, no finding
- `_append_columns.py`: the index-equality guard prevents the silent NaN-alignment case. The shallow copy leaves the caller's frame unmutated. The empty `new_cols` case returns `X` itself, which is documented behaviour. A duplicate column name in `new_cols` is an edge case only.
- `_bench_timing_shared.py`: `best_of`, `median_time` and `best_of_args` are correct. Warmup and min/median semantics match their docstrings.
- `make_tee_print` in `_bench_shared.py`: it warns once on a closed log file and does not hide the failure. The `file=` override is correct.
- `bench_eng_base_set_cache.py`: the identity assertion precedes timing. The seed is fixed. The cached path tokenizes once and the old path twice, which is the claim being benchmarked.
- `bench_argsort_batch.py`: the trials are paired and interleaved. Both variants use the same seed. The bit-identity check compares the right quantity.
- `bench_joint_count_dtype.py` (head): the int32 twin and the case generator are consistent with the docstring.
- A scan of all manifest files found no salted `hash()` use and no global `np.random.seed`. The only `random.seed(0)` is inside the `__main__` guard of bench_eng_base_set_cache.py. The broad `except Exception as exc` handlers in the benchmarks record or print the error and do not swallow it silently.
- `support_set` in `bench_mrmr.py` is stored sorted, so the `!=` comparison in `_aggregate.py` is order-safe.

- 08-F1: FIXED. _aggregate.py: dropped the redundant 'if bef and aft'; the missing-capture case now returns the skip message in the warnings list (still logged) so main prints it to stderr. Updated test_cluster10_aggregate_version_policy.py, which pinned the old [] return. Tests: tests/feature_selection/test_cluster10_aggregate_version_policy.py, tests/feature_selection/_benchmarks/test_bench_helpers_edges.py

- 08-F2: FIXED. _aggregate.py: REGRESSION_THRESHOLD default is now 0.9 (10% jitter margin); module docstring updated. The --regression-threshold flag still overrides it. Tests: test_bench_helpers_edges.py

- 08-F3: FIXED. bench_ks_stability.py: untimed warm calls (single and multi-split) before the timed loops. Tests: benchmark script, no test

- 08-F4: FIXED. _bench_shared.py print_stage_table: zero total no longer divides by zero. Tests: test_bench_helpers_edges.py
