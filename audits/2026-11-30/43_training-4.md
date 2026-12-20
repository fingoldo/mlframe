# Audit 43: training-4 (read-only)

Scope: the 67 files of manifest 43_training-4 at master c7cba51dc (composite/*, composite/discovery/*, discovery/_benchmarks/*). The following were read in full: `_winkler.py`, `conformal.py` lines 1-520, `_eval.py` lines 140-220 and 600-660, `cache_store.py` lines 330-400. The rest got a grep sweep (hash(), swallowed exceptions, global RNG, `pass` handlers) and were not read line by line. This audit is shallow: the remaining files, notably the benchmarks, are not covered.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 43-F1 | P3 | src/mlframe/training/composite/discovery/_eval.py:185 | correctness | The bootstrap memo key and the MI-baseline memo key (line 623) are `hash(valid_screen.tobytes())`, a 64-bit hash with no equality check on the mask. A collision silently reuses another mask's `MI(y,X)` replicates or baseline. | Two different domain-filter masks on the same base collide (about 2^-64 per pair). The gain for the second transform is then compared against the wrong baseline, with no error. | Key on the bytes themselves, or on `(n_valid, blake2b digest)`. |
| 43-F2 | P3 | src/mlframe/training/composite/conformal.py:244 | correctness | In `calibrate_conformal`, when the calibration set is too small to split (half < 2), sigma_hat is fitted and scored on the same rows. The in-sample scores are anti-conservative, which the comment above (lines 224-230) says the split exists to avoid. The "inf rank covers it" argument only holds for small alpha. | n_cal=3 and alpha=0.5 gives a finite rank of 2 and a quantile on in-sample normalised scores. The band can under-cover. | Fall back to the absolute score, or return inf, when the split is impossible. |
| 43-F3 | P3 | src/mlframe/training/composite/conformal.py:99 | correctness | `_conformal_internal_split` tests `time_ordering is None or is False` and `is True` by identity. A numpy bool such as `np.True_` or `np.False_`, which `_is_temporal_` may be, falls through to `np.asarray(...).ravel()` and raises a shape ValueError, or is taken as a 1-element key. | `calibrate_conformal(..., time_ordering=np.False_)` raises "time_ordering has 1 entries" instead of doing a random split. | Normalise with `isinstance(time_ordering, (bool, np.bool_))` before the identity checks. |

## Checked, no finding
- `_winkler.py`: the njit kernels, the numpy fallback, alpha validation, the empty-input and zero-weight guards, and per-group dropping of code<0 rows are consistent with each other and with the docstring.
- `conformal.py`: `conformal_rank` and `conformal_quantile` (finite-sample rank, inf on too few points, NaN filtering), `_fit_sigma_model` (bincount, floor), `_sigma_for`, CQR (signed score, negative radius, lower<=upper), and the `_normalize_groups` NaN sentinel.
- `cache_store.py` `get`: the oversize and missing-file misses, the fail-closed pickle load, and the warning on corrupt entries are sound. The LRU-touch failure is debug-logged and non-fatal, which is acceptable.
- `_eval.py`: the bootstrap replicate sharing is lock-guarded, and failed replicates stay NaN and are recorded in `fails` rather than invented.

- 43-F1: FIXED. _eval.py: memo keys use _mask_key = (n_valid, blake2b-128 digest) for both the bootstrap and MI-baseline memos. Tests: tests/training/test_conformal_split_calibration_misc.py

- 43-F2: FIXED. calibrate_conformal: when the split is impossible, falls back to absolute scores with constant sigma 1 instead of in-sample normalisation. Tests: tests/training/test_conformal_split_calibration_misc.py

- 43-F3: FIXED. _conformal_internal_split normalises np.bool_ to bool before the identity checks. Tests: tests/training/test_conformal_split_calibration_misc.py
