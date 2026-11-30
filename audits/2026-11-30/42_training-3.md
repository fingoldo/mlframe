# Audit 42: training-3 (read-only)

Scope: partial read only. Fully read: composite/_quantile_edges.py, composite/_calibration_binning.py, callbacks/stop_file.py. The remaining files of the 104-file slice (numba kernels, benchmarks, cb/*, other composite modules) were NOT read in full. Master commit c7cba51dc.

| ID | Severity | file:line | Class | Finding | Failure scenario | Suggested fix |
|---|---|---|---|---|---|---|
| 42-F1 | P2 | src/mlframe/training/composite/_calibration_binning.py:93 | correctness | NaN probabilities are not filtered: np.max propagates NaN to conf, np.digitize puts NaN beyond the last edge (clipped into the last bin), and the NaN adds into bin_conf mean and ece | proba row containing NaN -> its bin_conf, ece become NaN or the top bin is polluted, silently | drop non-finite rows (or raise) before binning |

## Checked, no finding
- quantile_bin_edges: discrete-axis fallback and constant axis handled; bins_for_rows monotone and capped.
- stop_file callbacks: callback return conventions for CatBoost/XGBoost/LightGBM/Lightning are consistent with each library.

- 42-F1: FIXED. top_label_calibration_bins drops rows with non-finite probabilities before max/argmax/digitize; docstring updated. Tests: test_w1201_p2_batch_12.py::test_42_f1
