# Audit 49: training-10 (read-only)

Scope: partial read of the 58-file slice at master c7cba51dc. Read in full: core/_target_rows.py. Read in part: feature_handling/apply.py (content-token helpers), feature_handling/fingerprint.py (pandas payload). The remaining files were only grepped for swallowed exceptions and salted hashes, not read in full.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 49-F1 | P2 | src/mlframe/training/feature_handling/apply.py:707 | correctness | `_target_content_token` hashes `np.ascontiguousarray(arr).tobytes()`. For an object-dtype target (pandas string or object labels) that yields the PyObject pointer bytes, not the label content. | Two multi-target suites with equal string labels held in different objects get different tokens, so the cache misses. Different label content that reuses addresses after GC can get the same token, so one target's fitted target-mean or WoE encoder is replayed for another. | For object dtype, use `pd.util.hash_pandas_object(...)` or `pl.Series.hash`, as `_text_column_content_token` does. |
| 49-F2 | P3 | src/mlframe/training/feature_handling/apply.py:671 | correctness | `_text_column_content_token` returns the literal 0 for any frame that is neither polars nor pandas. The docstring says the literal-0 collision was fixed. | A non-polars, non-pandas frame passed here gets token 0 and shares one cache slot with every other such frame. | Return the `id()` fallback, or raise. |

## Checked, no finding
- core/_target_rows.py: `mask_signature` includes the mask size, so equal-prefix masks of different length do not collide. `build_target_rows` keeps `split_idx[pos] == idx`. `without` rebuilds the signature from the dropped set.
- feature_handling/fingerprint.py: the `_fp_cache_key` `hash(tuple(cols))` is process-local, and the cache is in-memory only.

- 49-F1: FIXED. feature_handling/apply.py _target_content_token: object-dtype targets are hashed by content via pd.util.hash_pandas_object(index=False) instead of PyObject pointer bytes. Tests: test_49_f1

- 49-F2: FIXED. _text_column_content_token returns an id()-based token for frames that are neither polars nor pandas, instead of the literal 0. Tests: tests/training/feature_handling/test_text_column_token_unknown_frame.py
