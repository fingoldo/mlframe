# Device-to-host copies in the 10000x5 fit (2026-12-02)

Script: D:\Temp\exp\d2h_census.py (wraps cupy.asnumpy and cupy.ndarray.get, runs x10k5.py in-process). Log: D:\Temp\exp\d2h.log.

Total device-to-host copies in one fit: 7750.

Top callers (caller of the copy, count):
- cupy internal ndarray.get via asnumpy: 3184 (caller depth 2 is inside cupy; not attributed further)
- null_scores_device (credit null, _unary_credit_null_gpu): 779
- _grid_tables (target-transform grid, the auto-device path added this session): 492
- _orthonormal_columns (credit rank eigenvalue read, one per pass by design): 320
- unique_columns_device (_family_columns_dedupe_cuda): 258
- abs_corr_zerofill_fused -> ndarray.get: 168
- _orthonormal_blocks: 160; _design_arrays_device_impl: 160; scores (interaction): 160

Reading: the copy count is large, but earlier measurements (project_mrmr_small_fit_is_latency_bound_2026_12_02) found that cutting hundreds of copies moved the wall by under 0.3 s. The copy count is therefore not the lever for the 1 s target; the serial host orchestration between the decisions is.
