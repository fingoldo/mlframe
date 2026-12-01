# Audit 11: feature_selection-4 (read-only)

Scope: 87 benchmark/helper files under src/mlframe/feature_selection/_benchmarks (master c7cba51dc). Only a targeted pass was done (kernel tuning generator, GPU kernel timer, hash/seed and swallowed-exception greps across the slice); the many one-off round4/tt_* bench scripts were not read line by line.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 11-F1 | P3 | src/mlframe/feature_selection/_benchmarks/gen_default_tuning.py:165 | robustness | load_existing_defaults docstring says "Never raises", but it catches only FileNotFoundError, JSONDecodeError and OSError. A UnicodeDecodeError (a ValueError that is not JSONDecodeError) propagates. | The committed defaults file has non-UTF-8 bytes (e.g. a Windows-1252 rewrite), so generate_defaults crashes instead of regenerating. | Catch ValueError, which covers both JSON and Unicode decode errors. |

## Checked, no finding
- gen_default_tuning.py generate_defaults: skip_existing/force logic, fallback to prior entry, and sorted deterministic output are consistent.
- gpu_kernel_timer.py: the monkeypatches are restored in a finally block, and the debug-level swallow of numba internals failure is documented in the code.
- No builtin hash() used for seeding in the slice (adversarial_scenarios uses blake2b).

- 11-F1: FIXED. load_existing_defaults now catches (OSError, ValueError), which covers UnicodeDecodeError, and logs at WARNING. A missing file stays a quiet fresh skeleton. Tests: tests/feature_selection/test_bench_scripts_robustness_guards.py
