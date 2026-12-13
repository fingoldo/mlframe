# ORCH — mrmr_audit_2026-12-07 (speed of fit orchestration)

Read-only. No source edits, no tests or benches run. Git base `6ddfc01fe`. Every claim is a read of the cited line; magnitudes marked "unverified" have no measurement behind them and need the bench named in the finding.

## Scope

- `_mrmr_fit_impl/_fe_stage_planned.py` (270), `_fe_stage_concurrency.py` (373), `_fe_stage_dispatch.py` (99), `_fe_stage_waves.py` (104), `_fe_stage_cascade_run.py` (197), `_fe_stage_merge.py` (32), `_fit_impl_core_parts.py` (988, fit loop lines 56-208 read), `_hybrid_orth_family_variants/_concurrent.py` (~150, read to line 140)
- `_fe_device_scheduler.py` (149), `_edge_pool.py` (97), `_fe_family_timing.py` (334, header and wrappers only), `_fe_plan/_solve.py`, `_fe_plan/_machines.py`, `_fe_plan/_durations.py` (entry points)
- `_mrmr_fe_step/_step_pairmi.py` (debias path), `_step_score_parts2.py` (materialise), `_step_core.py` (structure only)
- `_fe_dominant_candidate.py` (111-133, 47-48)
- `mrmr/_mrmr_class*.py` prologue: `_mrmr_class_fit_helpers.py:255-261`, `_mrmr_class.py:3616`, `_fit_impl_stages/_inputs.py:112,189` (read by grep only)

## Findings

### ORCH-1 — Critical path: early_a runs alone, then the dominance gate, then the three later cascades; the planner never sees early_a  [P2, 100k x 1000]
- **Disposition**: REJECTED-PRIOR (decided 2026-12-07, not implemented). The overlap this proposes is limited by VRAM, not by planning: the planner log of the 100000 x 1000 run (`ft_wave`) shows the hybrid group alone already split into [head_group2, group1_tail, group4], [group3], [routing] with group3 held 55.5 s and routing 65.1 s for `order` (the 4 GB card admits three lanes at once), and the four-way run of early_a with the cascades measured 315.4 s against 252.7 s (`_fe_stage_cascade_run.py:37-41`). A single plan over early_a's lanes and the three cascades would face the same budget with more stages waiting, and a stage discarded by the dominance early stop would still have spent its VRAM and wall. Re-open on a card with room for the lanes of both groups.

**Where:** `_mrmr_fit_impl/_fe_stage_cascade_run.py:182-194` (`_run_fe_stage_cascades`: early_a first, `dominant_candidate` at line 182, then `_run_later_cascades` at 185); `_fe_stage_cascade_run.py:67` (`run_planned_cascades` receives only `[early_b, mid_a, mid_b]`).
**What:** early_a runs on the real estimator, then the serial dominance check, then `run_planned_cascades` over the three later cascades. The hybrid lanes inside early_a are a second, separate plan (`_hybrid_orth_family_variants/_concurrent.py:103`, group `hybrid_variants`). The later cascades read `_X_step_input`, not early_a's output, so they have no data dependency on early_a.
**Why:** Stages measured at 100k x 1000: early_a 85 s, then the later cascades (max 51 s) run after it, with the GPU about 50 % busy while a stage runs. Two plans in sequence means the overlap across the two groups is never planned. The 4-way attempt (`_run_four_stages_together`, `MLFRAME_FE_STAGE_CONCURRENCY_EARLY_A=1`) used the old weight split (`run_stages_concurrently`, not the planner) and measured 315.4 s against 252.7 s on the 4 GB card (code comment, `_fe_stage_cascade_run.py:37-41`). That rejection is prior work (see Prior-wave section) and is not re-proposed as-is.
**Fix:** Put early_a's own lanes and the three later cascades into one `run_planned_lanes` instance (`_fe_stage_planned.py:103`) with the planner's VRAM demands and budgets, so the planner decides the overlap instead of the 4-way weight split. The dominance early stop must still decide what is folded: keep the cascades' state only up to the first stage the sequential run would have reached, as `merge_count` in `run_stages_concurrently` does now (`_fe_stage_concurrency.py:358-373`). The cost of a discarded stage is the risk this has to bound.
**Bench:** `fit_transfers.py 100000 1000` with a new env switch selecting the one-plan path, against the current default, same process, two orders. Report walls, `fe_plan_report_` makespan vs realized, OOM count in the log, and H2D bytes. Unverified gain; the upper bound is the later-cascade wall (~51 s) minus contention.

### ORCH-2 — Per-pair Python loop in the prevalence debias, once per FE step  [P2, 100k x 1000 and 10k x 5]
- **Disposition**: COMPLETED (3b6dacfc9: vectorised guard, test_undersample_guarded_bias.py)

**Where:** `_mrmr_fe_step/_step_pairmi.py:639-646` (`for _api, _apr in enumerate(_auto_chunk)`, `_pair_mm_bias[tuple(sorted(_apr))] = _b`); called from line 460 inside the per-step pair pass (`_debias_pair_mis_by_prevalence`, def at 603).
**What:** For every pair of the candidate pool (about 500 k pairs at 1000 columns, chunks of 50 000 at line ~620) the code runs a Python iteration with `float()`, a division, a branch and a `tuple(sorted())` dict write. The same file already fixed the identical pattern at line 95 ("a per-pair ``tuple(sorted(...))`` was seconds at 500000 pairs"); the debias site was not converted.
**Why:** Serial, GIL-held, on the host while the GPU is idle, and redone for every FE step because `numeric_vars_to_consider` is rebuilt per step (line 95 comment). Magnitude unverified: order of 0.5 to 1 s per step at 500 k pairs (estimate from the per-pair cost of a dict write, not measured).
**Fix:** Compute `_kj`, `_rpc` and the under-sample mask with numpy over the chunk arrays `_auto_pa`, `_auto_pb`, then write the dict in one pass with `zip(...).tolist()`, the same form as line 95. Second step: the raw-raw pairs' bias does not change between FE steps, so memoise it per fit keyed on the pair of raw column names (the existing `_pair_mm_bias` already is per call; a fit-scoped memo is the change).
**Bench:** new file `_benchmarks/bench_pair_debias_vectorised.py`: 1000 columns, 100 000 rows, time `_debias_pair_mis_by_prevalence` before and after, check the two dicts are equal key by key and value by value.
**Test:** `test_equals_the_per_pair_loop` and `test_an_under_sampled_pair_gets_zero_and_a_filled_one_keeps_its_bias` (tests/feature_selection/fe/test_undersample_guarded_bias.py) — the vectorised bias equals the per-pair loop, with an under-sampled pair and a well-sampled pair.

### ORCH-3 — Whole-frame copies and column-at-a-time DataFrame inserts in the FE materialise path  [P2, 100k x 1000]
- **Disposition**: REJECTED for the column-at-a-time inserts (py-spy --gil of the 100000 x 1000 fit, 4336 samples: `_step_score_parts2.py:371` 0 samples, `:683` 1 sample, `_group2.py:81` 0; all pandas block-manager frames together 2.35 percent, `concat` 0.95 percent, `_consolidate` 0.16 percent, so the named sites are not a lever; the `.attrs` row-signature token the frame store reads would also have to survive a `concat`); the four mid_a `pd.concat` calls stay open as measured 0.95 percent upper bound

**Where:** `_mrmr_fit_impl/_fe_stage_cascade_mid_a.py:286`, `:780`, `:840`, `:924` (`X = pd.concat([X, pd.DataFrame(_new, index=X.index, copy=False)], axis=1)`, one per family); `_mrmr_fe_step/_step_score_parts2.py:370-371`, `:562-563`, `:682-683` (`for _jc, col in enumerate(new_cols): X[col] = new_vals[:, _jc]`).
**What:** Each mid_a family that appends columns concatenates the full frame (the frame is copied, `copy=False` only affects the new block). The materialise loops insert one column at a time into a pandas frame; each insert on a fragmented frame re-allocates blocks.
**Why:** Four full-frame copies inside one concurrent stage, and each stage holds its own private estimator copy, so the copies stack with the 4-frame working-set factor (`_fe_stage_concurrency.py:56`). The insert loops are O(columns) Python calls with block fragmentation (pandas PerformanceWarning territory). Magnitude unverified: a 100k x 1000 float32 frame is 400 MB per copy.
**Fix:** Build each family's columns into one dict and call one `pd.concat` per family at the end of the family, or collect every new block of a step and concatenate once in `_fe_stage_merge._fe_merge_new_columns` (it already has the new-column list). For the materialise loops, `X = X.assign(**{name: arr})` is still one copy; preferred is one `pd.concat` of the step's block.
**Bench:** `fit_transfers.py 100000 1000`, count `concat` and `__setitem__` calls with cProfile on the mid_a stage only, plus `tracemalloc` peak for the stage. Unverified gain.

### ORCH-4 — Fixed per-call overhead on small fits: planner solve, machine probe, thread pools  [P2, 10000 x 5]
- **Disposition**: REJECTED by A/B (`fit_transfers.py 10000 5`, warm, three alternating pairs: `MLFRAME_FE_PLANNER=1` 21.2 / 21.2 / 21.2 s against `=0` 20.9 / 21.1 / 21.3 s, a mean difference of 0.1 s; the planner, its solver budget and its probe cost no measurable wall at this size, so skipping them changes nothing)

**Where:** `_fe_stage_planned.py:124` (`probe_machine()` on every `run_planned_lanes` call when `facts` is None), `:131` (`plan(model.instance, time_limit_s=PLAN_TIME_LIMIT_S)`, `PLAN_TIME_LIMIT_S = 0.2` at line 32); `_fe_plan/_solve.py:27-30` (CP-SAT runs for up to 0.2 s whenever the list schedule is not provably optimal and there are at least `_SOLVER_MIN_TASKS` tasks); `_edge_pool.py:85` (`ThreadPoolExecutor(max_workers=jobs)` created per `map_on_edge_pool` call); `_fe_stage_concurrency.py:353` (a new executor per concurrent section).
**What:** The planner runs twice per fit (cascades and hybrid lanes), each with a solver budget of up to 0.2 s, plus a device and RAM probe. The thread pools are rebuilt for every family call.
**Why:** 10000 x 5 fits wall 21 s with GPU 10 % (measured figure from the brief, not re-measured); a fixed 0.4 s of solver time is about 2 % of that and is paid even when the planner has nothing to choose among three stages. Magnitude unverified.
**Fix:** Skip CP-SAT when the list schedule already fits the stage count (the `_solve.py:27` guard covers only `optimal`); add a fit-scoped planner cache keyed by the stage-spec tuple; below a row threshold (say 50 000 rows x 20 cols) run the later cascades in order, the planner and its probe cost more than the stages' overlap.
**Bench:** `fit_transfers.py 10000 5` with `MLFRAME_FE_PLANNER=0` and `=1`, cProfile filtered to `plan`, `probe_machine`, `map_on_edge_pool`; 3 runs each, same process, alternating order.

### ORCH-5 — Dominance check on the serial path at 100k rows scores every column at full length  [P3, 100k x 1000]
- **Disposition**: REJECTED (measured 2026-12-07). `dominant_candidate` on a 100000 x 1000 float32 pandas frame takes 0.60 s warm (the linear estimate of 1.5 s was high). Screening on a 65536-row sample from 100000 rows would save a fraction of that, at most about 0.2 s of a 250 s fit, while changing the verdict path that the PLAN-SPEED-15 fixtures pin; not worth the equivalence risk.

**Where:** `_fe_dominant_candidate.py:47-48` (`_SCREEN_ROWS = 65_536`, `_SCREEN_MIN_ROWS = 4 * _SCREEN_ROWS`), `_fe_dominant_candidate.py:121-127` (`_screened` returns all names below `_SCREEN_MIN_ROWS`); call at `_fe_stage_cascade_run.py:182`.
**What:** The screen only runs from 262 144 rows. At 100 000 rows every numeric column of the frame (raw plus engineered) is scored at full length on the single serial thread between early_a and the later cascades.
**Why:** Serial and device-idle. The 2026-11-09 tracker measured 0.22 s for 150 columns x 100 000 rows after the buffer fix (`audits/2026-11-09/_TRACKER.md:965`); at 1000 columns that scales to roughly 1.5 s (linear estimate, unverified). The screen itself is prior work (PLAN-SPEED-15, `audits/2026-11-23/_TRACKER.md:473`); only its threshold is re-opened here.
**Fix:** Lower `_SCREEN_MIN_ROWS` to `2 * _SCREEN_ROWS` (or make the screen apply once `n >= _SCREEN_MIN_SAMPLE` x 2) and check the equivalence the tracker states (verdict unchanged on the flipped-binary and rare-class fixtures).
**Test:** none: the finding was rejected (see the disposition: the screen was not worth the equivalence risk), so no screened-verdict test was written.

### ORCH-6 — Full-matrix code copy in every materialise call  [P3, 100k x 1000]
- **Disposition**: REJECTED (measured 2026-12-07). Appending 5 columns to a 100000 x 1000 int8 code matrix copies 100 MB in 0.036 s (hstack, mean of 5). There are four call sites (`_step_score_parts2.py` 547 and 671, `_cluster_aggregate.py` 691, `_group2.py` 89), each reached once per FE step or stage, so about 0.1 to 0.2 s per fit; preallocating spare capacity would touch the code-matrix ownership of every consumer for that.

**Where:** `discretization/_code_dtype.py:52-` (`append_code_columns` returns `np.append`-style new array), called at `_mrmr_fe_step/_step_score_parts2.py` (escalation block around line 530, fused block around line 670, and the unary/binary survivor block) — 3 call sites in `_mrmr_fe_step` and `_mrmr_fit_impl`.
**What:** Each call rebuilds the whole int code matrix (n x p, int8 or int16) to add a few columns.
**Why:** At 100 000 x 1000 int8 that is 100 MB copied per call, several calls per FE step. Unverified magnitude (memory bandwidth, expected tens of ms per call).
**Fix:** Accumulate the new code blocks of a step and append once at the end of the step, or preallocate spare capacity in `data`.
**Bench:** count `append_code_columns` calls and bytes copied in one `fit_transfers.py 100000 1000` run (instrument with a counter in a scratch copy, not in the repo).

### ORCH-7 — Serial host phases between the hybrid lanes and the group-2 stages  [P2, 100k x 1000]
- **Disposition**: REJECTED (ledger read 2026-12-07, run `ft_t23`, 100000 x 1000). The group-2 phases are not the serial tail: `orth_mi_three_gate` is 1.0 s, and `diff_basis`/`cluster_basis` do not appear in the stage ledger, which lists every span down to 17 s. The lane walls are group4 57.1 s, head_group2 49.0 s, group1_tail 43.3 s, group3 27.0 s against a 84.6 s `hybrid_variants` stage; 57.1 + 27.0 = 84.1 s, so the gap to the slowest lane looks like two planner waves on the 4 GB card (group3 after group4), not host work after the lanes. The planner log of a later run confirms it (`ft_wave`): planned waves [head_group2, group1_tail, group4], [group3], [routing]; the dispatcher held group3 for 55.5 s and routing for 65.1 s, both for `order`. The reading was first an inference from the numbers; the lever, if any, is the planner's wave packing (the four-way concurrent form was measured slower and OOMs, see the cascade note in `_fe_stage_cascade_run.py`).

**Where:** `_hybrid_orth_family_variants/_concurrent.py:128` (`acc = g2(X=acc, phase="pre", **kwargs)`), `:130` (`phase="post"`), with the `_fold_group2_stage` merges between them (lines 129, 131).
**What:** Group 2's "pre" and "post" phases run on the main thread after the five-lane plan returns, so they start only when the slowest lane ends. Only the bootstrap and KSG stages were moved into lanes.
**Why:** On the critical path of the 84 s `hybrid_variants` stage. The share of wall taken by `g2 pre/post` is not in the brief and was not measured (unverified).
**Fix:** Read the stage ledger (`fe_plan:hybrid_variants:*` events and the `g2` spans) on the 100k x 1000 run; if `pre`/`post` exceed a few seconds, move the family that does not read group-1's columns into a lane, as was done for bootstrap and KSG.
**Bench:** ledger dump of one `fit_transfers.py 100000 1000` run, grouped by stage name.

### ORCH-8 — Process-wide edge-job count without a lock on the read  [P3, concurrency]
- **Disposition**: FUTURE. Not a speed item and not reproduced: the count is the number of cascades running together, set by `concurrent_stages` and lowered by `stage_finished`, so the audit's increment-and-decrement counter changes its meaning (the count of a wave, not a depth). It matters only when two fits run in threads of one process; the effect is a wrong pool size, never a wrong result. Needs a decision on the semantics (per-fit counter in a context variable) before a test can pin it.

**Where:** `_edge_pool.py:17-38` (`_ACTIVE_STAGES` list, `concurrent_stages` saves and restores `prev`), `_adaptive_nbins.py:699` (`_resolved_jobs // _ACTIVE_STAGES[0]`, read without `_ACTIVE_LOCK`).
**What:** `concurrent_stages` restores the value it saw on entry rather than decrementing. Two fits in parallel threads (joblib threads, nested fit) interleave the save and restore, so the count after one fit ends can be the other's.
**Why:** Wrong pool sizing only (no wrong results), but it can leave the count at 1 for a later fit (serial edge pools) or at n for a fit that runs alone. Confirmed by reading only; not reproduced.
**Fix:** Keep a counter with increment on entry and decrement on exit, read under the lock in `_resolve_edge_jobs`.
**Test:** none yet: the finding is FUTURE (see the disposition); the counter semantics need a decision before a test can pin them.

### ORCH-9 — Stage-state merge uses O(n*m) identity-or-equality scans  [P3, 100k x 1000 merge tail]
- **Disposition**: DONE. `_appended_since` measured 38.2 ms for 50 appended names against a rebuilt list of 2000 (once per rebuilt list per merge); when both sides are all strings it now looks the names up in a set (same items, same order), other item types keep the `_same` scan (arrays, tuples, numbers). `test_appended_since_name_lists_use_set_lookup_and_keep_order`; the merge tests pass (8 passed).

**Where:** `_fe_stage_concurrency.py:146-150` (`_appended_since`: `any(_same(item, other) for other in rebuilt)` for every appended item), `_fold_changed` at 165-178.
**What:** For each list that a stage rebuilt, every appended item is compared against every item of the rebuilt list with `_same`, which on arrays is `np.array_equal` (device sync on cupy).
**Why:** Quadratic in list length at the serial tail of the planner. The lists are feature-name lists (strings), so the cost is small at present. Only a concern if a list grows into the thousands. Unverified.
**Fix:** Compare with a set of the names for string items; keep `_same` for arrays.

### ORCH-10 — `plan_stage_waves` fallback is reachable only with the planner off  [P3, quality]
- **Disposition**: FUTURE (as the finding itself says: do not delete the waves module until ORCH-1 is decided; ORCH-1 stays open). Quality item, no speed effect.

**Where:** `_fe_stage_cascade_run.py:62-79` (`_run_later_cascades`), `_mrmr_fit_impl/_fe_stage_waves.py` (whole file).
**What:** With the default planner on, `run_planned_cascades` returns a result or `None` (no plan); `None` then falls through to `memory_allows_concurrency`, then to the waves. The waves path is the pre-planner scheduler and carries its own partition enumeration.
**Why:** Two schedulers to keep consistent (both fold state in stage order, both need the device-slot rules). Not a speed issue.
**Fix:** Once the planner is measured as default-safe, delete the waves module or keep it as the `MLFRAME_FE_PLANNER=0` path only. Do not delete until ORCH-1 is decided.

## Proposed tests (beyond the per-finding ones)

- `test_later_cascades_fold_order_is_stage_order_under_planner` — with `run_planned_cascades` forced to a plan where stage 2 finishes first, the estimator's `hybrid_orth_features_` equals the order of the sequential run.
- `test_planner_skipped_below_row_threshold` — for 10000 x 5 the planner and the thread pool are not constructed (mock `probe_machine` and `ThreadPoolExecutor`, assert zero calls) — this is the ORCH-4 change; it fails today.
- `test_debias_chunk_failure_does_not_drop_other_chunks` — with one chunk raising in `pairwise_mm_joint_bias`, the other chunks' biases are still written (existing behaviour in lines 639-662, not covered by a named test).

## Prior-wave findings touching the cluster

- MR11-01 (`audits/2026-11-23/_TRACKER.md` and `audits/2026-11-20-perf/G_overlap_scheduling.md:42`): running early_a with the three cascades was rejected (60.0 s against 51.7 to 55.6 s). Still holds in the code comment `_fe_stage_cascade_run.py:37-41` (315.4 s against 252.7 s on 2026-12-07). ORCH-1 is a different proposal (one planned instance, planner budgets) and is not the rejected 4-way run; it needs its own bench before it counts as a re-try.
- PLAN-SPEED-15 (`audits/2026-11-23/_TRACKER.md:473`): dominance screen on a sample. Holds for n >= 262 144 (`_fe_dominant_candidate.py:48`). ORCH-5 re-opens the threshold only.
- PLAN-SPEED-14 (`audits/2026-11-23/_TRACKER.md:472`): the lazy-column prefetch. Not touched here.
- AUD23-24 (`audits/2026-11-23/_TRACKER.md:545`): the MM bias is written to its own dict and subtracted only in the pre-pass gate. Holds; ORCH-2 changes how the dict is filled, not what it holds.
- The pair-MI prefill canonicalisation (`_step_pairmi.py:82-100`) already uses array calls; ORCH-2 names the debias site, which was not converted.
- `_fe_stage_concurrency.py:17` cites 2026-11-03 measurements for the concurrent cascades; still the default.

## Verified-clean

- `_fe_stage_dispatch.py:44-56`: the dispatcher waits on a `Condition` with a 1 s timeout and `notify_all` on every enter and leave; no busy loop, and no deadlock path (a stage that fits nowhere alone is admitted when nothing runs, line 40-41).
- `_fe_device_scheduler.py:115-134`: slot pools are persistent and their limit is set under `_SLOT_POOLS_LOCK`; the comment at 115-117 explains why pools must outlive slots, and the code does that.
- `_fe_stage_concurrency.py:95-106`: `private_copy` copies only the top-level containers; arrays are shared by reference and the merge compares them by identity first (`_same`, line 113), so no whole-frame copy happens per stage.
- `_fe_stage_planned.py:145-146,186`: stage order and the fold order are fixed, so the plan changes timing only (the module docstring says the same; I checked the fold loop at 370-373 of `_fe_stage_concurrency.py`).
- `_fe_family_timing` wrappers: one `perf_counter` pair per family call (module docstring); the RSS poller is opt-in (`MLFRAME_FE_FAMILY_RSS`).
- `_fe_plan/_solve.py:36-38`: the returned plan is checked (`_checked`) before the executor uses it.

## Not verified (open questions for the next wave)

- Whether the three later cascades each recompute the quantile codes of the same raw columns (the candidate for memoisation across stages). Grep `_fe_content_memo` and `_column_fingerprints` callers in `_fe_stage_cascade_early_b.py`, `_mid_a.py`, `_mid_b.py` first.
- The wall share of `g2 pre/post` (ORCH-7) and of `map_on_edge_pool` callers on 100k x 1000 (no ledger read here).
- `_mrmr_class_fit_helpers.py:374,379` (`np.asarray(X)[idx]`) runs only on a subsample branch; its frequency per fit was not traced.
