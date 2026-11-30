# Audit C: GPU, resources and concurrency (read-only)

Scope: module-level caches, temp files and memmaps, and GPU cache/lock patterns under src/mlframe (wavelet_dwt, _cmi_cuda, _honest_oj_fused_gpu, _column_arena, _joblib_safe, rfecv/_cb_border_cache). The sweep was shallow: most of the cupy, numba and joblib surface was not read. Master commit c7cba51dc.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| C-F1 | P3 | src/mlframe/feature_selection/filters/_column_arena.py:147 | resource-leak / dead code | `ColumnArena` creates temp memmap files in `_new_chunk` (line 65) and removes them only in an explicit `close()`. There is no `__del__`, `weakref.finalize` or atexit hook. `close()` also swallows `OSError` from `_remove_quietly` (line 21), so files still mapped on Windows are left behind. Grep shows no caller in src; only tests and the uncalled-functions meta test reference the class. | An arena that is built, spilled to memmap files and dropped without `close()` leaves `mlframe_arena_*.bin` files of up to memmap_bytes each in the temp dir. | Wire the arena into the FE path, or classify it as uncalled. Add `weakref.finalize(self, _cleanup, files)` and an atexit sweep so an abandoned arena cleans up. |

## Checked, no finding
- wavelet_dwt.py `_FILTER_CACHE`: guarded by a lock, and `setdefault` makes the race benign.
- info_theory/_cmi_cuda.py `_FORDER_CACHE`: guarded by a lock, keyed on id with a weakref identity check. Dead entries are purged on insert. `reset_cmi_forder_cache` is called from `_fit_scoped_release` and `_cmi_cuda_ktc`, so there is no unbounded growth.
- _honest_oj_fused_gpu.py `_kernel`: kernel compilation is serialised by a lock.
- _joblib_safe.py `fit_constant_memmap`: the lookup and publish share one lock block, the temp file is released on failure, the exception path returns the original array with a throttled warning, and atexit releases the cache.
- rfecv/_cb_border_cache.py: temp files go in a private directory and are removed in `finally`.
- _column_arena.py `append`: the per-name pending event protocol handles a failed write by releasing the slot. `__getstate__` refuses to pickle, as intended.
