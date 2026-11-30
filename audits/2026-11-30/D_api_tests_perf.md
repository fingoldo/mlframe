# Audit D: API surface, tests and performance (read-only)

Scope: sampled src/mlframe/__init__.py and version.py, salted-hash and global-RNG sites (grep over src), the Fleuret/confirm seed helpers, the resident-operand content hash, Boruta shadow generation, family-credit provenance code, and tests that cannot fail (grep for `assert True`). Master commit c7cba51dc. Coverage is partial; this is a narrow sample, not a full audit.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| D-F1 | P3 | tests/feature_selection/mrmr/biz_val/test_biz_value_mrmr_fe_mechanisms/test_gpu_path_hybrid_fe.py:494 | test-quality | Comment says 'The "assert True" is here so the test never fails', but the code asserts `isinstance(_cupy_ok(), bool)`. The comment contradicts the code, and the test is a tautology that can only fail if the probe raises. | A reader assumes the sentinel enforces nothing and a failure in `_cupy_ok` surfaces as a test error. The test reports the GPU status only under `-s`. | Fix the comment, or emit the status via `record_property` or a warning so it appears without `-s`. |
| D-F2 | P3 | src/mlframe/feature_selection/filters/_fe_resident_operands.py:111 | correctness-risk | The stale-buffer guard for device operands keys on a 64-bit content hash: xxh3_64, the njit mix, or `hash(tobytes())`. The module note calls this "exactly as safe". The sibling `_fe_accuracy_gate.py:87` uses blake2b because a 64-bit collision returns the WRONG cached result. The two modules disagree about whether 64-bit keys are acceptable. | Two same-shape, same-dtype operands whose 64-bit hashes collide reuse a stale device buffer and give silently wrong MI. The probability is about 2^-64 per pair, so it is practically negligible. | Pick one policy. Either add a cheap second check (an extra independent 64-bit hash or a sampled-element compare), or document the accepted risk in both modules. |

## Checked, no finding
- src/mlframe/__init__.py and version.py: the deep-import convention is documented and consistent; no export drift found.
- fleuret_base_seed (_fleuret_confirm_gpu.py:405) and _confirm_predictor.py:196 use `hash(X)` on tuples of ints. These are not salted, so the seed is reproducible across processes.
- _dcd_swap.py: the salted `hash()` on name strings was already replaced by crc32.
- _recipe_core.py:290: `hash((kind, name))` is consistent with `__eq__` (equal objects hash equal); the caller contract is documented.
- _honest_mdlp_null.py:121 and _family_maxt_gate.py:522 use `hash(bytes)` only as in-process cache keys, which is fine.
- Numba kernels (sequence2vec_categorical.py:90, _mdlp_*_njit) call `np.random.seed` inside njit. This seeds numba's own RNG, not numpy's global one, so there is no cross-contamination. screen.py:86 restores the seeds afterwards.
- boruta_shap/_shadow_stats.py: both the fast path (F-ordered buffer) and the fallback `apply` path permute per column from the same `_rng`; no leakage found.
- _fe_family_budget.py family_credit: NaN gains are handled, and the unsupported `credit` modes raise.
- iterrows sites (_cat_pair_fe, _cat_triple_fe, orthogonal_* score tables) iterate over small candidate tables, not rows, so they are not hot paths.
