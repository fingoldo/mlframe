# Audit cluster 05: data_valuation (benchmarks subset)

Scope: master dd0284ce9, manifest `audits/2026-11-20/manifests/05_data_valuation.txt` (5 files under `src/mlframe/data_valuation/_benchmarks/`; `__init__.py` is empty). Read-only. Callers and definitions checked in `src/mlframe/data_valuation/*.py` and `tests/data_valuation/`.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 05-F1 | P2 | src/mlframe/data_valuation/_benchmarks/profile_data_valuation.py:42, 58, 61 (also 5-6) | Correctness (benchmark mislabel) | The "numpy_loop" arm calls `_knn_shapley_recursion.py_func`, which is the interpreted CPython body of the same `@njit` kernel (`_knn_shapley.py:33-34`). No pure-numpy reference backend exists in the package: `_score_one_batch` (`_knn_shapley.py:49-62`) only calls the njit kernel. The docstring's "keep both backends" acceleration-ladder claim (lines 5-6) therefore refers to a backend that does not exist. | Running the script prints `speedup=...x` that measures njit vs. CPython, labelled as njit vs. numpy. A reader deciding whether the numpy path "wins" gets a number for a comparison that is not being made. | Rename the arm to `interpreted_py` and fix the docstrings; or drop the claim and benchmark against a real numpy/vectorised reference if one is intended. |
| 05-F2 | P2 | src/mlframe/data_valuation/_benchmarks/profile_adversarial_reweighting.py:18-23 | Maintainability (duplication) | `_make_fixture` duplicates `make_blob_fixture` from `_dv_bench_shared.py:10-17`, which exists to stop exactly this drift (its docstring, lines 1-3). This copy is not wired to the shared builder. | Output: none today. If the shared fixture's label rule or RNG draw order changes, this benchmark silently keeps the old data and its timings are no longer comparable with the other two scripts. | Replace with `make_blob_fixture(n, 0, 8, 0)[:2]`, or add a `make_blob_fixture` variant returning train only. |
| 05-F3 | P3 | src/mlframe/data_valuation/_benchmarks/_dv_bench_shared.py:1-4 | Maintainability (docs) | Module docstring is ungrammatical and garbled ("used by several ... scripts in this directory: independently duplicated across those scripts, consolidated here"). Only two consumers exist: `profile_data_valuation.py:21` and `profile_training_weight_adapter.py:20`. | none, maintainability | Rewrite as one sentence naming the two consumers; list the third script once it adopts the helper (see 05-F2). |
| 05-F4 | P3 | src/mlframe/data_valuation/_benchmarks/profile_training_weight_adapter.py:25-38 | Test gap (harness validates nothing) | The docstring (lines 1-4, 26-27) states the goal: wall-clock stays roughly flat past `max_valued_rows`. `bench_wall_vs_n_train` only prints the timings. It does not check a growth ratio, nor that the cap is active (no assertion on the number of valued rows). | If the cap regresses and the cost goes back to quadratic, the script still exits 0 and prints numbers. | Add a non-failing ratio report (wall at 2M / wall at 20k) and a `valued_rows` count from the adapter, or document that the script is manual-only. |
| 05-F5 | P3 | src/mlframe/data_valuation/_benchmarks/profile_data_valuation.py:17-19 | Maintainability (nit) | `import functools` is placed after `import time` and a blank line, separate from the other stdlib imports. | none | Move it into the stdlib group at lines 12-16. |
| 05-F6 | P3 | src/mlframe/data_valuation/_benchmarks/ (all 4 non-empty files) | Test coverage gap | No test under `tests/data_valuation/` imports or references `_benchmarks`, `make_blob_fixture`, or the profile scripts (grep verified). The shared fixture has no direct test. | none, coverage | Low priority. A smoke test that imports each script and runs its fixture helper at tiny sizes would catch signature drift (for example a changed `knn_shapley` or `training_sample_weight_from_valuation` keyword). |

No P0 or P1 findings in this subset.

## Checked, no finding

- Fixture binding: `functools.partial(make_blob_fixture, n_features=8, seed=0)` (`profile_data_valuation.py:23`) and `partial(..., n_val=2000, n_features=12, seed=0)` (`profile_training_weight_adapter.py:22`) bind the positional `n_train` correctly for every call site.
- `dro_reweight_fit` call sites (`profile_adversarial_reweighting.py:51, 63`) pass `rho`, `n_rounds`, `n_splits`, `rng` as keyword-only args, matching `_adversarial_reweighting.py:89-101`.
- `_fit_fn(X, y, w)` (`profile_adversarial_reweighting.py:26-32`) matches the `fit_fn` contract. `_loss_fn(y, pred)` receives `proba[:, 1]` via `_predict_for_loss` (`_adversarial_reweighting.py:186-191`, called at line 165), so the bench's binary log-loss is applied to the right shape.
- `knn_shapley(..., k=5)` keyword usage (`profile_data_valuation.py:36, 72`) matches `_knn_shapley.py:71`.
- `_knn_shapley_recursion` is `@njit(cache=True, fastmath=True)` (`_knn_shapley.py:33`), so `.py_func` at `profile_data_valuation.py:58` exists and does not raise AttributeError.
- Timing hygiene: each timed section calls the function once beforehand to warm numba (`profile_data_valuation.py:34, 49, 69`; `profile_training_weight_adapter.py:31-32, 46`), so JIT compile time is excluded.
- `make_blob_fixture` labels are `int64` and the features are float64, which fits the `y_train[order] == yb[r]` comparison in `_score_one_batch` (`_knn_shapley.py:60`).
- `_benchmarks/__init__.py` is empty, and the absolute import path used by the two consumers resolves.


## Dispositions

- 05-F2: FIXED. the duplicated fixture delegates to the shared builder, with the same draws; benchmark-only
- 05-F6: FIXED. tests/data_valuation/test_dv_bench_shared_fixture.py covers the shared builder
- 05-F1: DEFERRED. benchmark-script cleanup not done in this pass; low impact
- 05-F3: DEFERRED. benchmark-script cleanup not done in this pass; low impact
- 05-F5: DEFERRED. benchmark-script cleanup not done in this pass; low impact
- 05-F1: FIXED. The recursion benchmark's second arm is labelled interpreted_py and the docstring says it is the CPython body of the njit kernel, not a numpy backend (no such backend exists). Test tests/data_valuation/test_cluster05_recursion_bench_labels_the_interpreted_arm.py.
- 05-F3: FIXED. The shared fixture's docstring is rewritten to name its consumers. Docs only.
- 05-F5: FIXED. functools moved into the stdlib import group. Import order only.
- 05-F6: FIXED. Smoke test imports each benchmark script and builds its fixtures at tiny sizes, so signature drift surfaces in the test run. Test tests/data_valuation/test_cluster05_benchmark_helpers_smoke.py.

- 05-F4: PARTIAL. The profile script now returns the walls and prints a growth report (wall ratio vs n_train ratio) and the docstring says it is manual-only and reports without failing. NOT done: a valued-row count, because the adapter exposes none. Test: test_growth_report_compares_wall_growth_with_n_train_growth.
