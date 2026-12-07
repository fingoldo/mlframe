Written for: the maintainers reviewing the 24-hour CUDA kernel profiling task.

# analytic_p_value (_numba_utils_cross_module_twin_gpu), wall 2026-12-04

Kernel: one thread per candidate. Wrapper analytic_p_value_dev has NO production caller; the only caller is the test.
Production uses the device function analytic_p_value_dev inside the root-decision kernel (root_decision_packed), which is
profiled separately (audits/2026-12-04/profiles/numba_utils_root_decision.md).

Wall per call (median of 5, device includes upload and download), host estimated per value from 2000 values:
- C=1e3: device 0.28 ms, host ~0.73 ms
- C=1e5: device 1.45 ms, host ~61 ms
- C=1e6: device 12.5 ms, host ~750 ms
Max abs error vs host _analytic_p_value: 1.1e-16.

Conclusion: the kernel is fast and correct. It is not registered for KTC because no production code path calls the wrapper;
registering it would create a sweep entry for a call that never runs. Revisit if a caller appears.
