# 16 inference: read-only audit

Scope: manifest `16_inference.txt`, 7 files, all under `src/mlframe/inference/_benchmarks/` (634 lines). All 7 were read in full. Production modules (`src/mlframe/inference/*.py`) were checked only by grep and short reads for signatures and call-site behaviour, and are not audited here. Worktree: `C:\Users\Admin\AppData\Local\Temp\claude\838757565bfd39b2\3b4210e4-725a-43c3-b654-e9a8d7406a2b\scratchpad\wt_audit`.

No P0 or P1 findings. All 7 files are cProfile/timing harnesses, not production code paths, so findings are benchmark-validity, maintainability or doc issues.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 16-F1 | P2 | `src/mlframe/inference/_benchmarks/bench_time_budget_ensemble.py:17-19, 22-27` | perf / validity | `_FastModel.predict` returns zeros in microseconds and the budget is 0.05 s, so the cutoff branch `time_budget_ensemble.py:112-114` is never taken. The 20-model case always runs all models. | Timings report the no-cutoff path only. A regression in the early-stop logic would not show in this harness. | Add a model with a sleep-based cost (for example about 5 ms each) and assert `ensemble.last_n_models_used_ < n_models` in the timed loop. |
| 16-F2 | P2 | `src/mlframe/inference/_benchmarks/bench_recursive_forecast.py:26, 43` | perf / validity | The update function is the identity `lambda f, p, s: f`, so the lag feature is never updated. The per-step feature-update cost (`recursive_forecast.py:140` and the forecast loop) is not timed. | A 50-step, 50k-series timing reflects only predict overhead. Real pipelines that rebuild features each step will look much faster than they are. | Use a real update that writes the prediction into the lag column (for example `f.assign(lag_1=p)`), and time it. |
| 16-F3 | P2 | `src/mlframe/inference/_benchmarks/bench_shap_oof_per_fold.py:136-138` | silent exception swallowing | `except Exception` around `import shap` prints a message and calls `SystemExit(0)`, so a missing shap is reported as success. | In CI or a release check, the bench passes with no measurement when shap is absent. | Re-raise, or exit non-zero, or use `pytest.importorskip`-style explicit skip, so a missing dependency is not a pass. |
| 16-F4 | P3 | `src/mlframe/inference/_benchmarks/bench_shap_oof_per_fold.py:107-114` | perf | `new_path` copies SHAP rows with a Python loop `for j, ridx in enumerate(te): rows[ridx] = v[j]`, inside the timed region. | Adds Python overhead to the NEW timing, so the reported speedup is understated. Small in absolute terms. | Vectorise: `out = np.empty((len(X), v.shape[1])); out[te] = v`, and time the same way for both paths. |
| 16-F5 | P3 | `src/mlframe/inference/_benchmarks/bench_shap_oof_per_fold.py:15-18, 42-50` | API/contract (docs) | The docstring says "catboost+shap importorskip" and the run line sets `CUDA_VISIBLE_DEVICES=""`. The code uses `try: from catboost ... except ImportError` at lines 42-50 and never sets the env var. | A reader who follows the documented run command gets different behaviour than described. | Make the docstring match the code, or set the env var in `__main__` and use `importorskip`. |
| 16-F6 | P3 | `src/mlframe/inference/_benchmarks/bench_shap_oof_per_fold.py:24, 26` | dead code | `import logging` and `logger = logging.getLogger(__name__)` are never used in this file (grep confirms one occurrence of `logger`). | None, maintainability only. | Remove both lines. |
| 16-F7 | P3 | `src/mlframe/inference/_benchmarks/bench_shap_oof_per_fold.py:76-83, 140-141` | API/contract | `identity_probe()` computes `bit_identical` and returns it, but `__main__` at line 140 discards the return and nothing gates on it. The docstring (lines 8-13) says the compute change is clean only if the probe is bit-identical. | The harness prints a non-identical result and still reports success, so a correctness regression in the identity claim goes unnoticed. | Assert or exit non-zero when `bit_identical` is False, or print a clear verdict line. |
| 16-F8 | P3 | `src/mlframe/inference/_benchmarks/profile_native_gpu_shap.py:58-59, 61, 80, 85` | silent wrong result (latent) | The return value of `native_xgboost_gpu_shap_contribs` is never checked. It returns `None` when `native_gpu_shap_available` is False (`src/mlframe/inference/native_gpu_shap.py:45-56, 77-82`). The harness would then time a no-op and report a huge ratio. | Not reachable in the current harness, because the model is fit with `device="cuda"`, which makes the availability check pass. If the device check changes, the reported ratio is silently inflated. | Assert the result is not None before timing. |
| 16-F9 | P3 | `src/mlframe/inference/_benchmarks/profile_native_gpu_shap.py:52, 78` | API/contract | `device="cuda"` is hard-coded in both `sweep()` and `profile()`, with no availability guard. The sibling bench `bench_shap_oof_per_fold.py:134-138` guards the shap import and exits cleanly. | On a CPU-only machine the bench fails inside XGBoost fit with no clear message. | Guard with a CUDA availability check and skip with a message, consistent with the sibling bench. |
| 16-F10 | P3 | `src/mlframe/inference/_benchmarks/bench_logical_constraints.py:52-59, 65, 71, 77` | validity | The bench prints no backend name. Backend choice goes through a KTC cache lookup with `async_sweep=True` (`src/mlframe/inference/_ktc_dispatch.py:100-125`, `logical_constraints.py:_apply_hard_pass`), so the same invocation can time different backends across runs with no record. | Timing numbers cannot be attributed to a backend, which weakens the comparison in the docstring-style "warm both njit variants" comment. | Record `choose_logical_constraints_backend(...)` output alongside each timing line, or force the backend with the env override for the bench. |
| 16-F11 | P3 | `bench_entity_prediction_collapse.py:17-67`, `bench_group_zero_sum_constraint.py:63-91`, `bench_logical_constraints.py:80-90`, `bench_recursive_forecast.py:59-76`, `bench_time_budget_ensemble.py:57-73` | duplication | The same cProfile/pstats print block is copied into five files. | None, maintainability only. | Move a `profile_call(fn, n_stats)` helper into one shared module under `_benchmarks/`. |

## Checked, no finding

- `bench_logical_constraints.py:52-53` warm-up: `_run(50, ...)` warms the single-thread njit kernel because `n < _PARALLEL_THRESHOLD=20_000` (`logical_constraints.py:35`), and `_run(30_000, ...)` warms the parallel variant. The comment is accurate.
- `bench_entity_prediction_collapse.py:38`: the weighted quantile numba kernel `_weighted_quantile_by_group_numba` (`entity_prediction_collapse.py:20-21`) is warmed before timing. The unweighted quantile and mean paths are pandas-only (`entity_prediction_collapse.py:84-95`), so no JIT cost is hidden in those timings.
- Call signatures match production for all bench calls: `collapse_predictions_by_group` (`entity_prediction_collapse.py:62-64`), `apply_group_zero_sum_constraint` (`group_zero_sum_constraint.py:94-101`), `apply_logical_constraints(mode=...)` (`logical_constraints.py:128-132`), `discover_logical_constraints_soft(min_confidence=...)` (`logical_constraints.py:270-273`), `recursive_multi_step_forecast` (`recursive_forecast.py:23-30`), `diagnose_error_accumulation` (`recursive_forecast.py:72-80`, shapes `(n_steps, n_rows)` match `_run_diagnose` lines 41-42), `TimeBudgetEnsemble.__init__` and `compute_value_per_ms` (`time_budget_ensemble.py:46-52, 73-74`).
- `synchronize_gpu_if_available` (`mlframe/utils/gpu_sync.py:17-29`) is a safe no-op when cupy or torch is not loaded, so `profile_native_gpu_shap.py:22, 36, 39` do not raise on CPU-only hosts.
- `bench_group_zero_sum_constraint.py` has no JIT warm-up, which is correct because `group_zero_sum_constraint.py` has no `@njit` (grep).
- `bench_shap_oof_per_fold.py:112-113` identity of OOF indexing: `te` indexes the rows of X, and the per-fold models are trained on `tr` only, so the NEW path is leakage-free.
- Production `explainability.py:224-231` contains both a `explainer(X_test)` branch and a fallback `explainer(X)` branch. The bench docstring's claim (`bench_shap_oof_per_fold.py:3-4`) describes only the fallback path. Not filed because it is outside the manifest.
- Test coverage: these benches are harnesses, not tests. Coverage of the production public functions was not assessed in this pass.


## Dispositions


- 16-F1: FIXED. New _run_cutoff uses a sleep-cost model against a tight budget and raises unless last_n_models_used_ < n_models; the main block times it. Test: test_the_cutoff_benchmark_really_takes_the_early_stop_branch.

- 16-F2: FIXED. The forecast benches use _write_prediction_into_lag (f.assign(lag_1=prediction)) as the per-step update, so the feature rebuild is timed. Test: test_the_recursive_forecast_bench_uses_a_real_feature_update.

- 16-F3: FIXED. A missing shap now exits with status 2 and a message instead of status 0. Test: test_a_missing_shap_is_not_reported_as_success.

- 16-F4: FIXED. new_path writes each fold with out[te] = v (one allocation, shape taken from the first fold) instead of the Python row loop inside the timed region.

- 16-F5: FIXED. Docstring now matches the code: no CUDA_VISIBLE_DEVICES in the run line, no importorskip claim; states the catboost-or-sklearn fallback and the exit codes.

- 16-F6: FIXED. Unused logging import and logger removed.

- 16-F7: FIXED. main unpacks identity_probe(), prints a VERDICT line and exits 1 when the probe is not bit-identical. Source-level pin in test_shap_oof_bench_source_matches_its_documentation (the run needs shap and a fitted model).

- 16-F8: FIXED. require_cuda_and_native_path raises when native_xgboost_gpu_shap_contribs returns None, and doubles as the warm-up call in sweep() and profile(). Test: test_native_gpu_shap_profile_refuses_a_no_op.

- 16-F9: FIXED. cuda_available() probes a one-tree GPU fit and the script exits with status 2 and a message on a CPU-only host. Covered with 16-F8.

- 16-F10: FIXED. hard_backend(n, n_labels, n_rules) reports the backend the hard-swap pass dispatches to (env override, tuned region or size fallback) and each hard-pass timing line prints it. Test: test_logical_constraints_bench_reports_the_backend.

- 16-F11: FIXED. New inference/_benchmarks/_profiling.py (profile_block, format_stats); the five benches use it instead of five copies of the cProfile block. Test: test_profile_block_prints_the_header_and_the_table.
