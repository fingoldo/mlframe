# _heldout_gate_gpu (2026-12-08, GTX 1050 Ti) - NOT default

Device scoring of the held-out cubic gate (`_heldout_smooth_r2_fast`, 500 calls, 3.3 s thread time at 100000 x 500): sort + two searchsorted ranks, float64 power sums, batched 4x4 solve.
Standalone, 64 columns x 100000 rows: 0.091 s device against 0.46 s serial host. In the fit (interleaved, 100000 x 500): scan prefetch 1.12 s device against 0.76 s pooled host; TOTAL_WALL 120.9 / 135.7 s
device against 116.7 / 121.7 s host. The ranks (sort + searchsorted, 64 % of the block) and the float64 sums (1/32 rate on this card) cost more than the pooled host while other stages hold the device.
Batched argsort + run-length average ranks was tried instead of the per-column sort: 0.087 s against 0.060 s, slower. Opt-in `MLFRAME_HELDOUT_GATE_DEVICE=1`; equivalence in tests/feature_selection/gpu/test_heldout_gate_gpu.py.
