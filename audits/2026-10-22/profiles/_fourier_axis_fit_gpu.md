# _fourier_axis_fit_gpu (2026-12-08, GTX 1050 Ti)

`(lo, span)` of the Fourier axis of every scanned column and power in one device pass (median, 1.4826 MAD, the 10x outer band with its share and gap test, 3x scale bounds), as `_fit_fourier_for_col` / `_detect_heavy_tail_numpy` / `_robust_lo_hi` of `hermite_fe/_hermite_robust`; a collapsed-MAD column is fitted by the host function. Entry `fourier_axis_fit_backend` (host per column against the device block; swept: device on every size of the grid).

Host cost before: 1100 `_fit_fourier_for_col` calls, 6.33 s of thread time inside the 3.11 s wall of generate_extra_basis_features (100000 x 500, instrumented run).
Equivalence: tests/feature_selection/gpu/test_fourier_axis_fit_gpu.py (clean, spiked, lognormal, uniform, tied and collapsed-MAD columns, powers 1 and 2, rtol 2e-5).
The device work is cupy reductions (median sort, min / max, masked extremes), no custom kernel; counters are not recorded for them. Fit, 100000 x 500: 124.0 and 125.6 s, GPU_UTIL 37.8 and 38.0 %.
