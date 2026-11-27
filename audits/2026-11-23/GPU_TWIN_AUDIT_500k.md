# GPU twin audit of the MRMR phases, 500000 x 1000 ALL (run 1127h, 2026-11-27)

Method: every ledger row over 1 s of the run; the mean GPU and CPU load of the hardware timeline inside the row's window (windows of concurrent phases overlap, so the load is an upper bound for the
phase itself); the module of the phase read for a device path. A phase is listed here when its leaf work runs on the host (GPU load under about 15 percent) or its device path fails and falls back.
"Twin" = a device implementation under a kernel-tuning entry with host/device sweeps; "profile" = nvprof/ncu record under `audits/2026-10-22/profiles/` for RawKernels (CUDA.md).

| # | phase (ledger row) | wall s | gpu % | state before | what the leaf work is | action | status |
|---|---|---|---|---|---|---|---|
| 1 | stage:categorize_dataset | 45.4 | 2 | device twin exists, fails (OOM at 2.4 GB scratch on a 4 GB card), host njit takes it | per-column quantile edges + searchsorted of 1000 columns x 500000 rows | column-block radix device binner, KTC | todo |
| 2 | binned_numeric_agg + stage:decide_replay | 30.0 + 28.1 | 3-4 | host (OOF stats per pair, replay decision) | per-pair OOF cell stats and replays | device block like cat x num | todo |
| 3 | stage:assign_support_tail / support_fe_max_steps_pass / final_subsumption / selection_compaction | 21.9 / 13.3 / 12.6 / 3.4 | 3-4 | host | post-selection CMI / redundancy passes | read, twin | todo |
| 4 | stage:dcd_discover_and_swap | 20.1 | 2 | twin for the member null only | cluster discovery + swap relevance | read remaining | todo |
| 5 | stage:screen_predictors (2nd) | 56.0 | 7 | host confirm loop | permutation confirmation | read | todo |
| 6 | conditional_basis_routing | 21.2 | 15 | partly | routing MI per gate column | twin | todo |
| 7 | orth_mi_three_gate | 17.1 | 9 | partly | three-way gate MI | twin | todo |
| 8 | conditional_gate | 13.9 | 18 | partly | gate x operand sweep | twin | todo |
| 9 | triplet / quadruplet | 12.0 / 11.8 | 13 / 26 | partly | triple products MI | twin | todo |
| 10 | greedy_cmi_fe_construct / mi_greedy | 18.5 / 7.8 | 18 / 2 | partly | greedy CMI | twin | todo |
| 11 | extra_basis / diff_basis / integer_lattice / hinge | 9.9 / 3.7 / 2.8 / 2.0 | 6 / 1 / 14 / 0 | host | column transforms + scoring | twin | todo |
| 12 | stage:pair_usability_verdicts / pair_prescan_keys / maxt_mm_bias | 11.0 / 5.0 / 6.0 | 2 / 3 / 1 | host | usability corr operands; occupied joint K per pair | twin | todo |
| 13 | stage:fe_rejection_ledger | 8.3 | 1 | host (DataFrame of 373k rows) | pandas build, not a GPU kind of work | columnar build | todo |
| 14 | stage:materialise_and_finalise (fe_step_part6) | 11.5 | 5 | host | column materialisation | read | todo |
| 15 | orth_mi_ensemble / orth_mi_meta | 5.9 / 25.2 | 7 / 51 | meta has a device path | ensemble scoring | twin ensemble | todo |
| done | cat_num_interaction | 27.6 -> 5 at 500000 x 200 x 6 | | host | | device block under KTC `cat_num_interaction_backend` | done (b6c249adb) |
