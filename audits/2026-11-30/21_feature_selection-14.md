# Audit 21: feature_selection-14 (read-only)
Scope: 45 files of the feature_selection/filters slice (mi_greedy*, missingness, mrmr_fe_step, mrmr_fit_impl). Master c7cba51dc. This pass was shallow: a full-slice scan of exception handling, hashing, RNG and mutable-default patterns, with callers opened for the hits. The files were not all read line by line.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 21-F1 | P3 | src/mlframe/feature_selection/filters/_missingness_fe.py:285 | performance | For k > 63 columns the row signature is a Python loop of `hash(tuple(arr[i].tolist()))`, which is O(n*k) in interpreted code. A 64-bit hash of a bit tuple is also not unambiguous, although the docstring at line 272 calls it "unambiguous". | n=5M rows with k=100 columns: millions of tolist and tuple allocations, so tens of seconds. Different patterns can in principle collide and merge into one label. | Pack into several uint64 words with the njit bitpack and combine them, or use `np.unique(axis=0)` or `np.packbits` and view the bytes as a void dtype. Correct the docstring. |

## Checked, no finding
- `_mi_greedy_cmi_fe_steps.py::_cached_card` (line 592). The cache is lock-protected and keyed on content (xxh3, with a hash() fallback) rather than id(). Its callers pass dev codes derived from the same host array.
- The `hash(tuple(ints))` fallback is deterministic across processes, because int hashing is not salted.
- The `except Exception` sites found by grep are mostly logged, best-effort, GPU-to-host fallbacks (`_modular_codes_gpu`, `_conditional_maxt_gpu`, `_step_pairs_prevalence`). I did not find one that hides a failure on a default path.
- No global `np.random.seed` calls, and no mutable default arguments, turned up in the grep over this slice.
- The remaining files were not read in full. This report does not clear them.

- 21-F1: FIXED. k>63 signature now packs 63-column chunks via the njit bitpack and folds the words with a vectorised multiply-xor mix (no Python per-row loop, deterministic); docstring no longer claims unambiguous. Tests: tests/feature_selection/filters/test_missingness_pattern_wide_signature.py
