# Audit 45: training-6 (read-only)

Scope: slice of 65 files under src/mlframe/training/composite (master c7cba51dc). Time-boxed: all swallowed-exception sites in the slice were grepped and opened, and the smearing path (_smearing.py and its three callers), _oof_split.py, and _fit_steps.py clip bounds were read. The remaining files were NOT read in full, so this report is not exhaustive.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 45-F1 | P3 | src/mlframe/training/composite/ensemble/_oof_split.py:103 | dead-code | `eval_groups` is always a plain list built at line ~92, so the `.tolist() if hasattr(...)` branch is unreachable, and the `set` + `list(set)` round trip before `np.isin` is redundant. | None (no wrong result); misleading code that suggests an ndarray path exists. | Use `np.isin(g, eval_groups)` directly. |

## Checked, no finding
- _oof_split.py: group-aware carve keeps whole groups on one side, falls back to skipping early stopping (not a group-blind tail) when the group carve is impossible; seed is explicit via default_rng(random_state).
- _smearing.py: residual sampling is seeded, non-finite residuals and non-positive weights are dropped, weighted mid-quantiles are consistent with the unweighted path; failure to predict is logged at WARNING (throttled), not swallowed at debug.
- _estimator.py:624 passes X_valid and t_train, which are row-aligned after the domain mask.
- _fit_steps.py clip-bound fallbacks (inf bounds on zero MAD) are consistent.
- glm.py, multi_output.py, model_card.py, post_shim.py, _inner_frame.py debug-level fallbacks are ImportError/TypeError narrow and benign.
- grouped_block_stacking.py _select_group and missing.py _with_column: polars null -> NaN via float64 cast, assign/with_columns do not mutate the caller frame.

- 45-F1: FIXED. _oof_split.py: removed the unreachable .tolist() branch and the set round trip; np.isin(g, eval_groups) is used directly. Tests: existing
