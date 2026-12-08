# _relevance_prefill_gpu (2026-12-08, GTX 1050 Ti, nvprof counters)

Relevance MI of a round's single-column candidates in one pass (`resident_observed_mi_and_bins`, kernel `analytic_obs_mi_bins_i8` plus `analytic_mi_from_hist`), the gain formed by the analytic-null rule of `mi_direct`. Entry `relevance_prefill_backend` (fused njit per column against the device pass; swept: device from 5000 rows at 128 columns).

`analytic_obs_mi_bins_i8` (500 columns x 100000 rows int8): 1.39 ms, achieved_occupancy 0.333 (the weakest of the three kernels; the shared histogram per block limits residency), sm_efficiency 99.4 %, ipc 1.90, warp_execution_efficiency 97.7 %, gld_efficiency 38.6 %, dram_read 35.0 GB/s. At 1.4 ms per 50 M cells the kernel is not a cost in the fit; occupancy is the open item if it ever is.
Equivalence: tests/feature_selection/gpu/test_relevance_prefill_gpu.py against `mi_direct` (rel 1e-6).
