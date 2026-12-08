# Host/device routes decided by a fixed threshold or an env var instead of the kernel-tuning cache

Found 2026-12-08 by reading the route gates of `src/mlframe/feature_selection/filters` (only gates between a host and a device implementation; caps, cache sizes and statistical floors are left out).
A site is listed when its decision does not consult a KTC entry. Status of each: OPEN unless stated. The check for each is the same: sweep both sides over (rows, columns) with `column_entry` / `host_device_sweep`, keep the fixed value only as the fallback.

## Fixed threshold, no KTC in the decision

| Site | Gate | Note |
|---|---|---|
| `_conditional_quantile_rank_gpu.use_device_cqr` | DONE: `cqr_backend` sweep (device chosen from 20000 rows on the development card, the fixed bound was 50000); `DEVICE_MIN_ROWS` is the pre-sweep fallback, `MLFRAME_CQR_DEVICE` forces a side | |
| `_honest_null_presort_gpu` | NOT a speed threshold: the floor protects the strict fit's residency budget (the order comes back to the host and is uploaded again; lowering it to the speed crossover added 2.1 MB of device-to-host traffic to a 30000-row strict fit). Keep until the order stays on the device | |
| `_ksg_cc_fast` | DONE: `ksg_cc_backend` sweep over the cell count (device from 100000 cells on the development card, the fixed bound was 200000); the device kernel is float32 so the sweep tolerance is atol 1e-4 / rtol 1e-3 (a first sweep with 1e-6 judged the device not equivalent and chose the host everywhere, against measured 10x device wins) | |
| `_mrmr_fe_step/_conditional_maxt` | `cells >= 1_000_000` | |
| `_mi_greedy_cmi_fe_binning` | `_GPU_QBIN_MIN_ROWS = 50_000`, `_HOST_ONLY_DEVICE_MIN_N = 200_000` | KEPT: `_GPU_QBIN_MIN_ROWS` is only a documented crossover note (the copies in `_mi_greedy_cmi_fe.py`/`_steps.py` are not read as gates); `_HOST_ONLY_DEVICE_MIN_N` is a floor on the strict-resident path only, where the device binner is the contract and the host branch exists to skip a pointless upload for host-consumed codes. `quantile_bin_backend` sweeps a different binner (`_quantile_bin_njit` against the device-cut twin), so its verdict does not transfer; a swept entry for this binner would need its own sweep and would still sit under the strict contract |
| `_fe_subsample` | `_DEVICE_STRATIFY_MIN_N = 200_000` | KEPT: one call per subsample draw (host quantile + digitize + unique on 1M rows about 0.9 s), no repeated-launch chain, and the device branch needs the strict-resident path, which is on from n >= 100000 anyway; a sweep would move one call by well under 1% of the fit wall |
| `_device_sort_safe` | `_PER_VECTOR_SORT_MIN_LEN = 80_000`, `_PACKED_MAX_LEN = 200_000` | packed route DONE: `fe_packed_sort_backend` (cupy against packed, swept over length x vectors); the sweep moved the crossover from the fixed four-vector rule (cupy won 4 vectors at 1000 and 15000 elements, packed won 2 vectors at 50000). `use_torch_sort` still ignores `fe_device_sort_backend` (below) |
| `_orthogonal_univariate_fe/_fourier_block_host` | `_SINCOS_MIN_ROWS = 20_000` | host algorithm choice (fused parallel pass or numpy), measured once at 100000 rows |
| `_dynamic_cluster_discovery/_dcd_swap_null` | `GROUPED_MIN_CELLS = 1 << 20` | algorithm variant |
| `_dcd_pair_su_batch` | `_CONTIGUOUS_MIN_PAIRS_ANY = 150`, `_BATCH_MARGINALS_MIN_COLUMNS = 8` | algorithm variant |
| `_family_maxt_gate_device` | `DEDUPE_MIN_COLUMNS = 32` | algorithm variant |

## Fixed floor placed in front of a KTC verdict

| Site | Gate | Note |
|---|---|---|
| `_quantile_codes_gpu._device_wanted` | `elements < DEVICE_MIN_ELEMENTS (1_500_000)` returns False before `use_device_quantile_codes` is read; `STRICT_DEVICE_MIN_ELEMENTS = 20_000_000` under strict-resident | DONE: outside the strict-resident path the floor is gone and `fe_quantile_codes_device` decides at every size (its pre-sweep fallback is still 1.5M). Re-swept: host at 30000, 128000 and 640000 elements, device at 1500000 and 6400000, so the verdict lands where the old floor was but follows the host. The strict bound stays: it is a contract |

## Env var only (no size gate, no KTC)

| Site | Variable | Default |
|---|---|---|
| `_mdlp_gpu_presort` | `MLFRAME_MDLP_GPU_PRESORT` | off, opt-in |
| `_usability_gpu` | `MLFRAME_FE_GPU_USABILITY` | off until "a host has verified" it; KEPT off: both usability passes row-subsample to about 3000 rows before scoring, where the upload and launch cost exceeds the reduction (the module's own measurement), and the corr is ULP-sensitive on this card; no size at which the pass runs reaches a device win, so a swept entry would only ever answer host |
| `_cluster_hierarchy` | `MLFRAME_SU_QUANTISE_GPU` | off by measurement: host wins at 100000 x 100 (0.24 s against 0.44 s) and 300000 x 100 (0.88 s against 1.25 s); the `n >= 0 and p >= 0` clause is a placeholder for a shape where the device wins, none measured yet (the SU quantiser runs once per hierarchy build) |
| `_unary_credit_logit` | `MLFRAME_FE_CREDIT_GPU` | switch only: whether a call uses the device is the swept `_unary_credit_logit_cuda.backend_choice`; nothing to convert |
| `_hinge_detect_gpu_resident` | `MLFRAME_FE_HINGE_GPU` | on under the strict-resident path only (auto from 100000 rows). Measured per column, host against device (same taus): 4000 rows 3.7 / 30.6 ms, 30000 19 / 31, 100000 68 / 49, 300000 243 / 67 (a column with no kink: 100000 13 / 12 ms, 300000 53 / 22). The crossover sits at the auto-strict row floor, so the gate is already where the measurement puts it; a forced strict run at small n pays up to 8x per column, which is the forced contract |
| `_orthogonal_univariate_fe/__init__` | `MLFRAME_UNIVARIATE_CELLS_DEVICE` | diagnostic opt-out only: whether the device pass runs is the swept `fe_basis_cells_device` (`use_device_cells`); the switch only decides whether the routed columns' cells are built in that same pass; nothing to convert |
| `_permutation_null_pair_resident` | `MLFRAME_FE_PAIR_MAXT_PERM_NULL_GPU` | gated by the VRAM cushion and the shared strict floor `fe_gpu_strict_enabled(n, p=n_pairs)` (see the STRICT-only section); no sweep of its own |
| `_sort_backend_ktc.use_torch_sort` | `MLFRAME_DEVICE_SORT_BACKEND` | torch off: one in-fit measurement (334 s against 253 s) replaced the swept verdict |

## Gates that were STRICT-only and are fixed

`_cmi_gate_scores_batched` and the candidate-batch sites in `_mi_greedy_cmi_fe_steps`, `_fe_cmi_redundancy_gate`, `_grouped_agg_fe`, `_fe_additive_fusion` now take the device under STRICT or the swept `cmi_candidate_batch_backend` crossover (`_cmi_candidates_on_device`).

## Still STRICT-only list, checked 2026-12-08

None of these is a plain STRICT switch. Each calls `fe_gpu_strict_enabled(n=, p=)`, which under the auto default applies one shared per-call floor: `n * p >= _STRICT_MIN_CALL_WORK` (1_000_000) and `p >= _STRICT_MIN_CALL_P_SHAPE` (8). The p floor was measured (wall paired and alternated at 100k and 300k rows; floors 2, 4, 8 and 16 gave the same wall); the work floor mirrors the CMI-bootstrap crossover. So the sites decide on a fixed shared number, not on a per-site swept verdict. `_family_maxt_gate` already has its own swept `_family_null_backend` next to the strict test. Open item: give the shared floor a swept per-site verdict where a site's own cost curve differs (DONE for `_mrmr_degenerate._gram_matrix`: `gram_backend` swept over the work-equivalent column count, single precision only because the host won every double-precision size, e.g. 500 x 100000 0.33 s against 0.95 s; the strict gate alone used to send a double-precision block to the card); nothing here shows up as an idle window in the 100000-row profiles, so it is ranked below the dispersed host gaps.

## Batched plug-in MI dispatch (`_plugin_mi_classif_batch_dispatch_uncached`), measured 2026-12-08

Fixed to the host njit route. Isolated: device 0.065 s vs njit 0.109 s (100000x64), 0.303 vs 0.528 s (100000x300), 0.089 vs 0.168 s (30000x300).
In the 100000x500 fit: njit TOTAL_WALL 130.9 s, GPU_UTIL 34.6%; `MLFRAME_MI_BACKEND=cuda` 129.5 s, 34.9%. No in-fit gain, so the route stays njit; the switch stays as the non-default override.

Update 2026-12-08 (later): the route is now the swept `plugin_mi_batch_backend` (`_plugin_mi_batch_ktc.py`; device from the first swept cell on this card). Alternated in-fit runs at 100000 x 500: forced cuda 121.4 and 120.5 s against njit 123.1 s; shipped route 120.9 and 120.8 s against njit 121.8 s. The earlier no-gain reading (129.5 against 130.9 s) was inside the run-to-run spread; two alternated pairs hold the 1 to 2.5 s gain. `MLFRAME_MI_BACKEND=njit|cuda` still forces a side.
