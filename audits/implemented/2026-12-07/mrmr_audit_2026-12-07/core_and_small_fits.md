# CORE — mrmr_audit_2026-12-07

## Scope

Read-only pass over the selection core and fit fixed overheads under `src/mlframe/feature_selection/filters/` (git `6ddfc01fe`).
Files read (LOC from `wc -l` where measured):

- `_screen_predictors.py` (628), `_screen_predictors_steps.py` (219), `_screen_predictors_gate.py` (244), `_screen_predictors_prescreen.py` (211)
- `_confirm_predictor.py` (score_candidates at 67, confirm_one_predictor at 301), `_confirm_predictor_score.py` (score_candidates_serial)
- `_evaluation_driver.py` (`_prefill_cond_MIs_gpu` at 54–185), `_evaluation_candidate.py` (`should_skip_candidate` at 30)
- `evaluation.py` (`evaluate_candidate` at 441, entry only)
- `_ktc_entry.py` (86), `_numba_warmup.py` (133), `../_numba_cache_deps.py` (265, package root, not in `filters/`)
- `_mrmr_validate_transform.py` (949; `_validate_inputs` 206, `_check_input_columns` 290, `_check_fit_footprint` 170, `transform` 504, `_recipe_replay_frame` 841)
- `_mrmr_fit_impl/_helpers.py` (`fe_decide_on_subsample` 515), `_fe_subsample.py` (`resolve_shared_fe_subsample_idx` 372)
- `_adaptive_nbins.py` (edge pool 621, `_resolve_edge_jobs` 679, `_cap_jobs_by_memory`), `_mrmr_class_config.py` (`_effective_n_jobs` 275), `_mrmr_class.py` (`__getstate__`/`__setstate__` 3334–3422)
- `_fe_interaction_prerank_kernels.py` (`_gpu_available` 322), `_pairwise_modular_rank_gpu.py` (400), `_fe_sufficient_summary_pairs.py` (482)
- `system/_ram_probe.py` (`host_memory` 73)

No test runs and no timings were taken. Every magnitude below is either a code fact or marked unverified.

## Findings

### CORE-1 — CMI prefill rebuilds all candidate keys and scans every (candidate, selected var) pair on every confirmation round  [P2]
**Where:** `_evaluation_driver.py:134` (`cand_keys = [arr2str(...) for ci in cand_indices]`), `:150` (`cached_keys_shadow = set(typed_keys(cached_cond_MIs))`), `:152–162` (`for z in selected_vars:` … `missing_pos = [j for j, ck in enumerate(cand_keys) if (ck + "|" + z_str) not in cached_keys_shadow]`).
**What:** `_prefill_cond_MIs_gpu` runs once per `score_candidates_serial` call (`_confirm_predictor_score.py`, called per round from `score_candidates`). Each call (a) re-encodes every order-1 candidate key with `arr2str`, although the candidate set is fixed for the whole interactions order; (b) copies the entire numba typed dict into a Python set; (c) for every selected var `z`, builds a fresh list comprehension that concatenates a string per candidate, so the string work is O(|Z| x |C|) per round and O(k² x C) over a fit with k selected vars. The comment at `:139–149` already states the intent (dispatch only missing pairs), but the missing-pair test is still a full scan.
**Why it is costly:** on the wide frame (1000 columns) the candidate count C is ~1000 and every round repeats steps (a)–(c). The per-z scan is necessary only for the newest z; the older z values were fully populated in earlier rounds. The regime is any all-numeric fit where the Fleuret CMI branch is active (`use_simple_mode` False, `max_veteranes_interactions_order == 1`, not SU/JMIM). Magnitude **unverified**; it is Python-side work that may or may not dominate the GPU dispatch it feeds.
**Fix:** (1) memoise `cand_keys` on the `cand_indices` tuple (or pass the keys down from the order loop, which builds `candidates` once at `_screen_predictors_steps.py:104`); (2) track which z were already fully written (a per-call `set` of z indices stored on the cache owner, or the length of `selected_vars` at the last call) and iterate only the z values added since; (3) replace the whole-dict snapshot at `:150` with the per-z check, or keep a Python-side shadow dict that the prefill owns. The numba dict stays the read path.
**Bench:** `_benchmarks/bench_prefill_cond_mi_rounds.py` (new): replay 30 rounds with C=1000 order-1 candidates and |Z| growing 1→30, cProfile `_prefill_cond_MIs_gpu` tottime and call counts, before/after; then one 10000 x 1000 numeric fit with `fit_transfers.py` to check selection equality (same `support_`) and wall.
**Test:** `test_prefill_cond_mi_only_dispatches_new_selected_var` — after round r, a spy on `conditional_mi_batched_dispatch` must see exactly one `z_index` value in round r+1 and must see no redispatch of earlier z; asserts on dispatch arguments, not timing.
- **Disposition**: REJECTED by measurement (same profile: the CMI prefill is 0.53 percent of the GIL samples and `_evaluation_driver` 0.30 percent in total; the O(k^2 C) rescan is not a lever at 100000 x 1000; re-open only if a profile of a fit with many selected variables shows it)

### CORE-2 — Per-round Python fan-out over every candidate in `score_candidates`  [P2]
**Where:** `_confirm_predictor.py:106–123` (per-candidate `should_skip_candidate(...)` with 12 keyword arguments, then `feasible_candidates.append`), then `_confirm_predictor_score.py` loop calling `evaluate_candidate(...)` with about 35 keyword arguments per candidate.
**What:** every confirmation round (`confirm_one_predictor` loop, `_confirm_predictor.py:347–356`) rebuilds the feasible list by a Python loop over all candidates and then calls the Python `evaluate_candidate` once per feasible candidate. Within the per-candidate skip check (`_evaluation_candidate.py:30–80`) the set membership tests and `[(subel in selected_vars) for subel in X]` list build run in Python.
**Why it is costly:** at 1000 columns, each round touches about 1000 candidates in Python before any MI work. The rounds scale with |Z| and with permutation re-scores (`confirm_one_predictor` retries). The only GPU-side work in this loop is the CMI prefill (CORE-1). The tracker has a MEASURED LOW SHARE entry for the GPU twin `score_candidates_device` (`audits/2026-11-09/_TRACKER.md:73`, 545), which does not cover this CPU loop; the CPU loop's share of a 1000-column fit is unmeasured.
**Repo signature win (not yet applied):** fuse the skip mask (failed/added/expected_gains/pruned mask) and the feasibility gather into one `@njit` kernel over an int array of candidate tuples, returning `feasible_idx`. The package uses `@njit` widely (for example `_numba_cache_deps.py` and the `evaluation` kernels; the exact kernel covering this loop is unverified), so an njit mask has precedent.
**Fix:** a njit `feasible_mask(cand_arr, flags_failed, flags_added, expected_gains, selected_mask, pruned_mask)`; keep `should_skip_candidate` as the scalar reference for the order > 1 branch, which has the engineered-lineage logic.
**Bench:** cProfile of one 10000 x 1000 numeric fit (`fit_transfers.py` with 1000 columns), `score_candidates` cumulative time, then the same with the mask kernel; selection equality is the acceptance check (per the selection-equivalence rule).
**Test:** `test_feasible_mask_matches_should_skip_candidate` — property test over random flag vectors and both `interactions_order` values, asserting the same feasible index list as the scalar loop.
- **Disposition**: REJECTED by measurement (py-spy --gil of the 100000 x 1000 fit, 4336 samples: `should_skip_candidate` 0 samples, `score_candidates` 3.25 percent of which `evaluate_candidate` (the MI work) is 2.77 percent, so the Python skip loop is about 0.5 percent at most; a njit mask would save well under one percent)

### CORE-3 — Local import executed per candidate inside `should_skip_candidate`  [P3]
**Where:** `_evaluation_candidate.py:62` (`from ._dynamic_cluster_discovery import should_be_pruned as _should_be_pruned`) inside the `if dcd_state is not None:` block, which runs once per candidate per round.
**What:** the import statement sits in the per-candidate path, inside a `try`.
**Why it matters:** a `sys.modules` hit plus attribute fetch per call (small, roughly a microsecond each in CPython, unverified), multiplied by 1000 candidates x rounds. It also swallows any import failure at `debug` (see CORE-10 for the same pattern).
**Fix:** hoist the import to the module top, or resolve `should_be_pruned` once per `score_candidates` call and pass it in.
**Test:** `test_dcd_prune_check_resolved_once_per_round` — spy on the import hook or on `should_be_pruned`; assert it is looked up once per `score_candidates` call, not per candidate.
- **Disposition**: REJECTED (measured 2026-12-07). The in-body import statement costs 0.66 us (timeit, 200000 calls); even 1000 candidates x 100 rounds is 0.07 s of a multi-minute fit, and the import is lazy by design: the module docstring says it keeps this file a dependency-free leaf. Hoisting would add a cross-module import for a gain below the run-to-run spread.

### CORE-4 — Numba cache digest re-stats every dependency on every cache load  [P2 for small fits]
**Where:** `../_numba_cache_deps.py:195–203` (`dependency_digest`: loops `for dep in deps: h.update(f"{_module_name_for(dep)}|{_stamp(dep)}")`), called from `:227–229` (`get_source_stamp` returns `(self._inner.get_source_stamp(), dependency_digest(self._py_file))`).
**What:** `dependency_files` is memoised per process (`:166–193`, comment at `:162` says so explicitly), but the digest is not. Numba calls `get_source_stamp` on each kernel cache lookup, so each lookup does `os.stat` on every transitive dependency file (`_stamp`, `:54–59`) and recomputes `_module_name_for` for each.
**Why it costly:** the brief's finding that numba cache loading is about 18 % of GIL samples at 10000 x 5 is consistent with this path, but I did not separate the locator's `os.stat` / hashing cost from unpickling the index and the `.nbc` payload. Magnitude **unverified**. On Windows, `os.stat` is slower than on POSIX, and the count is kernels x dependencies per load.
**Fix:** memoise `dependency_digest(py_file)` alongside `_DEPENDENCY_FILES`, keyed on the same process memo, and recompute only when `_stamp` of the kernel's own file changes (the digest is already a function of dependency stamps, so a stat-on-demand cache of the digest per kernel file is the only correctness-relevant invalidation). Keep the mtime-based semantics for dev edits by re-stamping at most once per fit entry.
**Bench:** count `os.stat` calls during a 10000 x 5 fit (monkeypatch `os.stat` counter in a one-off script under the scratchpad, not in the repo), and py-spy `--gil` of `fit_transfers.py 10000 5` before/after; the numba cache share should drop if this is the cost.
**Test:** `test_dependency_digest_memoised_within_process` — two calls on an unchanged tree do not stat the dependency files the second time (spy on `_stamp`); and `test_dependency_digest_changes_when_dependency_edited` (write a temp dependency, expect a different digest), so the memo cannot mask edits.
- **Disposition**: COMPLETED in part, rest FUTURE (the digest is memoised per process with `clear_dependency_memos()` for tests; measured on 10000 x 5 with a counter around `dependency_digest`: 1048 asks took 2.26 s before and 1.67 s after, wall 21.0 s before and 21.0 s after, so the repeated stat was not the lever; the remaining 1.67 s is the one-time regex read of every dependency file by `_facts` in each process, next action: persist `_FACTS` on disk keyed by (path, mtime, size) and bench `fit_transfers.py 10000 5` warm; `test_dependency_digest_is_taken_once_per_process`) Next action done 2026-12-07: `_FACTS` is persisted as JSON in the temp directory (`MLFRAME_NUMBA_FACTS_CACHE`, `0` turns it off), keyed by (path, mtime, size) so an edited file is parsed again; time in `_facts` for a cold import of `filters.discretization` (339 files, 3323 calls) 0.44 s to 0.20 s, the rest is the stat of each file; `tests/test_numba_cache_facts_persisted.py` (4 tests).

### CORE-5 — Import-time side effect starts a 5 s numba compile thread  [P2 for small fits, unverified]
**Where:** `_numba_warmup.py:111–133` (`start_import_time_warmup()` called at module import, line 133); imported at module top by `_screen_predictors.py:27`.
**What:** importing the screening module starts a daemon thread that compiles the `numba.typed.Dict` suite (the docstring says about 5 s and not disk-cacheable, `:6–8`). The opt-out is `MLFRAME_SKIP_NUMBA_WARMUP=1` or `MLFRAME_IMPORT_PREWARM=0`. The `start_background_prewarm` variant at fit entry (`_fit_impl_core.py:73–83`) is opt-in and already dispositioned as rejected (`_numba_warmup.py:85`), so it is not re-raised.
**Why it matters:** the thread holds numba's global compile lock while the main thread prepares data (`:115–119` already records that the lock serialises against the fit's own compiles). For a 10000 x 5 fit, the first fit can end up waiting on the compile, and for any process that imports mlframe without fitting, the 5 s compile is pure overhead. The `:113–119` notes cover the import-time thread's overlap with heavy imports but not the trade-off for a short fit. Whether the import-time compile helps or hurts a 21 s 10000 x 5 fit is **unverified**.
**Fix:** none proposed without a measurement. Make the default decision from data: the existing env var gives the switch.
**Bench:** `fit_transfers.py 10000 5` with `MLFRAME_IMPORT_PREWARM=0` against default, three alternating pairs in fresh processes (protocol of the 2026-11-21 note). Record fit wall, and time from import to first fit call.
**Test:** `test_import_prewarm_thread_not_started_when_opted_out` — with `MLFRAME_IMPORT_PREWARM=0` the module must not start the thread (spy on `threading.Thread`); currently no test asserts the opt-out path.
- **Disposition**: REJECTED by A/B (`fit_transfers.py 10000 5`, warm, three alternating pairs: `MLFRAME_IMPORT_PREWARM=1` 21.0 / 21.3 / 21.1 s against `=0` 22.0 / 21.9 / 22.0 s; the import-time warm-up overlaps the fit set-up and saves about 0.9 s, so it stays on)

### CORE-6 — `_ktc_entry.auto` swallows a KTC `choose` failure at debug level and silently pins the host path  [P2, silent-failure class]
**Where:** `_ktc_entry.py:74–81`: `try: if str(spec.choose(n_samples=...)) == "device": ... except Exception as exc: logger.debug("%s KTC choose failed (%s); host path", kernel_name, exc)`.
**What:** any exception from the tuning cache lookup falls back to the host kernel and is logged only at debug. The sibling registration failure at `:66–67` is logged at WARNING. The substituted value is the host answer, so results stay correct; the loss is the device path, which disappears from every call for the whole process without a visible signal.
**Why it is costly:** this is the silent-downgrade pattern the brief names (a fallback that disables a faster path with only a debug log). The regime is any environment where the cache object raises on each call (corrupt cache file, lock contention from another mlframe process); each call then pays the exception path as well.
**Fix:** route the failure through `log_throttle(logger, ..., logging.WARNING, ...)`, as `_adaptive_nbins.py:670` does for its own probe. Optionally remember the failure per kernel name so the throttle is per process.
**Test:** `test_ktc_choose_failure_logs_warning_and_uses_host` — make `spec.choose` raise; assert the host result is returned and a WARNING record names the kernel.
- **Disposition**: COMPLETED (the handler now logs one WARNING per kernel naming the exception type and message through `log_throttle`; the host answer stands; `test_ktc_entry_device_failure_is_visible.py`)

### CORE-7 — Uncached GPU probes on the fallback path  [P3]
**Where:** `_fe_interaction_prerank_kernels.py:322–335` (`_gpu_available()` imports cupy and calls `cp.cuda.runtime.getDeviceCount()` on every call; `_fallback_choice` calls it at `:335`), same shape at `_pairwise_modular_rank_gpu.py:400–411` and `_fe_sufficient_summary_pairs.py:482–491`.
**What:** these probes are not memoised, unlike `numba_cuda_can_compile` (`_internals.py:68`) and the `_CUDA_USABLE_CACHE` in `_fe_gpu_strict.py:190`. `_fallback_choice` runs on KTC cache miss and on the no-pyutilz path.
**Why it matters:** `getDeviceCount` is a driver call per dispatch. How often `_fallback_choice` runs per fit is **unverified**; it is bounded by the dispatch count, which at 1000 columns may be large.
**Fix:** memoise per process with the same policy gate (`gpu_globally_disabled()` must still be honoured: it reads the environment, so do not cache the environment-dependent result across tests that monkeypatch it; memoise only the `getDeviceCount` part).
**Test:** `test_gpu_device_count_probed_once_per_process` — spy `cupy.cuda.runtime.getDeviceCount`; two `_fallback_choice` calls issue one probe.
- **Disposition**: REJECTED (measured 2026-12-07). `cupy.cuda.runtime.getDeviceCount()` costs 0.083 us per call (2000 calls); a probe at that price per dispatch is unmeasurable, and a memo would only add a stale-count risk when `CUDA_VISIBLE_DEVICES` changes in a test.

### CORE-8 — Object-column inf scan runs a Python per-cell loop on any non-string object column  [P3]
**Where:** `_mrmr_validate_transform.py:327–334`: columns that `infer_dtype` reports as "string"/"unicode"/"bytes"/"empty" are skipped; every other object column goes through `if any(isinstance(v, (float, np.floating)) and np.isinf(v) for v in _obj_col_arr)`.
**What:** a Python generator over every cell. Columns that `infer_dtype` returns as "integer" or "boolean" cannot hold a float inf, yet they reach the loop.
**Why it matters:** O(n) Python per such column at fit entry; for a 100000-row object column of ints, the scan is a Python loop over 100000 cells per column. Small per call, but it runs on every fit and scales with width of mixed frames.
**Fix:** add `"integer"`, `"boolean"` to the skip set; for `"mixed-integer-float"`, `"floating"`, `"mixed"` keep the scan. Alternatively vectorise with `pd.Series.map`/`np.isinf` on `pd.to_numeric(errors="coerce")`.
**Test:** `test_object_int_column_skips_inf_scan` — an object column of Python ints must not invoke the per-cell predicate (spy on `np.isinf` or on the loop count); a mixed column with a float inf must still raise.
- **Disposition**: DONE. `infer_dtype` results "integer" and "boolean" join the skip set of the object-column inf scan in `_mrmr_validate_transform.py` (neither can hold an inf; "mixed-integer", "floating" and "mixed" are still scanned). `test_object_int_and_bool_columns_skip_the_per_cell_inf_scan` spies on `np.isinf`: no scalar call for int and bool object columns, six for a six-row float object column; the inf-in-object-column tests still pass (11 passed).

### CORE-9 — `_check_fit_footprint` calls `psutil.virtual_memory()` directly, not the cheap probe  [P3]
**Where:** `_mrmr_validate_transform.py:194–198` (`import psutil as _psutil; _available_bytes = int(_psutil.virtual_memory().available)`).
**What:** `mlframe/system/_ram_probe.py:73–85` (`host_memory()`) memoises the psutil function reference and documents the Windows call at 2.1 ms versus 3 µs for `GlobalMemoryStatusEx`. The fit-entry guard does not use it.
**Why it matters:** one call per fit (and one more for a LazyFrame), so about 2 ms per fit. Small but free to fix, and it is the only RAM probe on the fit entry that does not go through the shared helper.
**Fix:** `from mlframe.system import host_memory; _available_bytes = host_memory()[0]` inside the same try/except (the helper raises when neither probe works, which the existing except handles).
**Test:** `test_footprint_guard_uses_shared_ram_probe` — spy on `host_memory`; assert the guard calls it and still raises on an oversized footprint with a monkeypatched probe returning 1 GB available.
- **Disposition**: DONE. The fit-entry footprint guard reads `host_memory()[0]` (3 us through `GlobalMemoryStatusEx` on Windows, 2.1 ms for `psutil.virtual_memory()`); the try/except around it is unchanged. Note the helper reports the smaller of free RAM and free commit, so the guard is, if anything, more conservative on a host with a shrunken page file. `test_footprint_guard_reads_available_ram_through_the_shared_probe`; the lazy-frame guard test now patches `host_memory` instead of `psutil.virtual_memory` (the helper caches the first psutil function it sees, so a double installed before the first call is not noticed).

### CORE-10 — Per-call psutil `cpu_count` in resolver helpers  [P3]
**Where:** `mrmr/_mrmr_class_config.py:287` (`_effective_n_jobs`, resolved at each point of use), `_adaptive_nbins.py:630` (`_edge_pool`, per call), `_adaptive_nbins.py:691` (`_resolve_edge_jobs`, called at `:581` and `:800` per edge computation).
**What:** `psutil.cpu_count` is recomputed on every call, although the value is a per-process constant.
**Why it matters:** cheap per call (unverified; typically tens of µs), but these sit on paths that run per column chunk or per cascade. Memoise with `functools.lru_cache` on a zero-argument probe; keep `_effective_n_jobs` re-resolving per use if the sklearn-clone rule depends on it (the comment at `_mrmr_class_config.py:416` says the worker re-resolves, so memoise per process, not per estimator).
**Test:** `test_cpu_count_probe_called_once_per_process` (spy on `psutil.cpu_count`, two calls, one probe).
- **Disposition**: REJECTED (measured 2026-12-07). `psutil.cpu_count(logical=True)` costs 2.5 us and `logical=False` 4.9 us per call; the resolvers run per column chunk or cascade (hundreds of calls per fit), i.e. about a millisecond in total. `_adaptive_nbins._resolve_edge_jobs` already memoises its answer in `_resolved_jobs` (line 691), and the audit's own note says `_effective_n_jobs` must re-resolve per use, so a process-wide memo would gain nothing and risk the clone rule.

### CORE-11 — Recipe replay wraps the caller's ndarray in a DataFrame per transform  [P3, verified clean in cost]
**Where:** `_mrmr_validate_transform.py:851` (`pd.DataFrame(X, columns=list(self.feature_names_in_))  # copy-ok`).
**What:** `list(self.feature_names_in_)` is rebuilt per transform, and the constructor is given a 2-D ndarray, which pandas wraps without a data copy. The cost is the list build (O(p), negligible). Not a finding for performance; listed so the next wave does not re-audit it blind. The `# copy-ok` annotation is correct for the default pandas constructor; it would be wrong under a pandas version that copies ndarrays by default (unverified for the pinned version).
- **Disposition**: DONE, and the audit's "verified clean" was wrong. On the installed pandas 3.0.3 `pd.DataFrame(ndarray, columns=...)` COPIES the array: 1.47 s for 100000 x 1000 float32 (400 MB) per `transform`, against 0.0007 s with `copy=False`. `_recipe_replay_frame` now wraps a read-only view of the caller's array with `copy=False` (a write through a shared, writable buffer was measured to reach the caller's array, so the view is read-only: a stray write raises instead). `test_recipe_replay_frame_shares_the_callers_buffer`; 54 transform and recipe tests pass (ndarray promotion, identity fast path, cluster aggregate, chunk-14 regressions).

## Proposed tests (beyond the per-finding ones)

- `test_fit_fixed_overhead_no_per_call_probes` — with spies on `psutil.cpu_count`, `psutil.virtual_memory`, `cupy.cuda.runtime.getDeviceCount`, and `KernelTuningCache.load_or_create`, a second `fit` of the same frame in one process issues each probe at most once (regression guard for CORE-7/9/10).
- `test_screen_round_candidate_set_is_order_invariant` — shuffling the candidate list order must not change the selected `support_` (guards the key-caching change proposed in CORE-1).
- `test_numba_cache_locator_digest_changes_with_callee_edit` — edit a temp callee in a copied package tree, confirm the kernel's cache stamp changes (guards CORE-4's memo).

## Prior-wave findings touching the cluster

- `audits/2026-11-09/_TRACKER.md:73` and `:545` (TC11-05, TL11-14): `score_candidates_device` GPU twin measured low share and kept. Still holds. CORE-2 is the CPU loop in `_confirm_predictor.py`, a different function.
- `audits/2026-11-09/_TRACKER.md:1232` (TC11-BIN2): per-candidate resident binning fixed. Not re-checked here.
- `_numba_warmup.py:85` (bench-attempt-rejected 2026-11-07): background prewarm at fit entry gives no gain. Still holds per the note; not re-raised.
- `_numba_warmup.py:115–119` (bench-attempt-rejected 2026-11-21): import-time heavy-module imports and typed.List warm-up rejected. Still holds per the note; CORE-5 only asks for an opt-out bench on the small fit.
- `audits/2026-11-23/12_greedy_screen_gap.md`: `max_runtime_mins` expiring inside `score_candidates`. Not re-checked here; the code at `_screen_predictors_steps.py:145` shows the timed-out candidate is excluded from selection, consistent with that note.
- `mrmr_audit_2026-07-20/c2_screen_confirm.md:17` (seed not threaded into `mi_direct_gpu`/`mi_direct` in `evaluate_candidate`). Not re-checked; out of this cluster's scope.

## Verified-clean

- `resolve_shared_fe_subsample_idx` (`_fe_subsample.py:372–405`): returns None for `n <= size`, uses one seeded `default_rng`, and logs failures at WARNING (`:399–404`). Correct for the silent-fallback rule.
- `_recipe_replay_frame` (CORE-11): no full-frame copy on the ndarray path.
- `_check_input_columns` (`_mrmr_validate_transform.py:290–310`): float columns are scanned one at a time on the edge pool, with an early exit. No dense copy of the numeric block. At 100000 x 1000 the brief reports 2 s serial; now parallel.
- `transform()` identity fast path (`:520–550`): requires exact name and order equality for named frames, as the comment says.
- `_prefill_cond_MIs_gpu` correctness gate (`_evaluation_driver.py:94–108`): returns 0 (no-op) for multi-element candidates, non-Fleuret, SU/JMIM, and order > 1. The all-or-nothing round rule is sound and matches the docstring.
- `__setstate__` default injection (`_mrmr_class.py:3399–3422`) deep-copies mutable defaults; the fresh-instance defaults are cached per class (per the comment).
- `_check_fit_footprint` row checks (`:177–182`): rejects n=0 and n=1 explicitly; the RAM check is permissive when `available` is 0, and the comment states that choice.
- `dependency_files` memo (`_numba_cache_deps.py:162–193`) is correctly locked (`RLock`) around the memo test and write.
- `_resolve_edge_jobs` env override (`MLFRAME_EDGE_JOBS`) and the memory cap (`_cap_jobs_by_memory`): bounded by `_EDGE_RAM_CAP_BYTES`, correct.

## Note on the 10000 x 5 fe_step (10 s CPU)

The per-family fixed cost (KTC `choose` on every `auto` call at `_ktc_entry.py:75`, and the typed-dict/numba dispatch) is the likely fixed-latency component, but I did not profile it. The next concrete step is a cProfile of `fit_transfers.py 10000 5` restricted to `_mrmr_fe_step` and `_ktc_entry`, which is a single run and not part of this read-only pass.
