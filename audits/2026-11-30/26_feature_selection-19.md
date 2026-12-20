# Audit 26: feature_selection-19 (read-only)

Scope: manifest 26_feature_selection-19.txt (68 files under src/mlframe/feature_selection/filters). Master commit c7cba51dc. Only a small part of the slice was read in full (_safe_scale, _raw_module_cache, _renyi_alpha, _relative_uplift, and the except-handlers of _prewarm). The other files were not read, so the slice is largely unaudited.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 26-F1 | P3 | src/mlframe/feature_selection/filters/_safe_scale.py:46 | correctness | `unit_interval` tests `span > tol*max|x|` and returns zeros when the test is False. A NaN anywhere makes `min`/`max` NaN, the comparison False, and the result an all-zero column instead of a NaN or an error. | A column with one NaN becomes all zeros and looks like a valid "no variation" column. | Check `np.isfinite(span)` first and propagate NaN, or use `nanmin`/`nanmax`. Check the callers' NaN contract before changing it. |

## Checked, no finding
- _safe_scale.py: `standardise`, `guarded_scale`, `unit_vector` and `silverman_bandwidth` use consistent magnitude-relative guards. The `xp.where(ok, std, 1.0)` guard avoids a divide-by-zero.
- _raw_module_cache.py: the lock covers compile and insert. Pickling drops the lock and the modules. Per-d options are correct.
- _renyi_alpha.py: alpha==1 is rejected. NaN in a Gram matrix propagates as NaN instead of being clamped. The subsample uses a seeded `default_rng`. The Gram matrix is centred before the distance calculation. Units are documented. No bug found.
- _relative_uplift.py: a non-positive or non-finite baseline gives NaN. The scalar and array forms agree.
- _prewarm.py: the debug-level swallows are only on optional warmup paths. Genuine init failures log at warning.
- `hash()` in _target_encoding_fe.py:281-282 is used only for in-process cache keys, so per-process salting is harmless.

- 26-F1: FIXED. unit_interval: a NaN span now scales the finite entries (NaN entries stay NaN, all-NaN stays NaN, degenerate finite part gives zeros) instead of zeroing the column. Only caller _extra_basis_fe_proto._to_unit. Tests: tests/feature_selection/filters/test_safe_scale_unit_interval_nan.py
