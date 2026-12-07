# mrmr_audit_2026-12-07 — master tracker

4-agent parallel read-only audit (see `_BRIEF.md`) against git `6ddfc01fe`, emphasis on `MRMR.fit` speed. Reports: `orchestration.md` (ORCH), `gpu_kernels.md` (GPU), `host_hot_paths.md` (HOST), `core_and_small_fits.md` (CORE).
**Closed 2026-12-07. Totals: 42 findings.** Status legend: TODO / DONE (fixed, tested, benched) / DOC / REJECTED (with reason) / FUTURE (with reason). Magnitudes in the cluster docs are unmeasured claims until a row says DONE with numbers.

| Status | ID | Sev | Summary | Evidence |
|---|---|---|---|---|
| REJECTED | CORE-1 | P2 | CMI prefill rebuilds all candidate keys and scans every (candidate, selected var) pair on every confirmation round | py-spy: prefill 0.53 percent |
| REJECTED | CORE-2 | P2 | Per-round Python fan-out over every candidate in `score_candidates` | py-spy: skip loop 0 samples, score_candidates 3.25 percent (evaluate_candidate 2.77) |
| REJECTED | CORE-3 | P3 | Local import executed per candidate inside `should_skip_candidate` | 0.66 us per call; lazy by design |
| DONE | CORE-4 | P2 | Numba cache digest re-stats every dependency on every cache load | digest memoised per process (2.26 s to 1.67 s, wall unchanged); parsed jit facts persisted between processes keyed by (mtime, size): time in `_facts` on a cold subpackage import 0.44 s to 0.20 s, tests added |
| REJECTED | CORE-5 | P2 | Import-time side effect starts a 5 s numba compile thread | A/B 10000 x 5: prewarm on 21.1 s, off 22.0 s |
| DONE | CORE-6 | P2 | `_ktc_entry.auto` swallows a KTC `choose` failure at debug level and silently pins the host path | warning via log_throttle, test_ktc_entry_device_failure_is_visible.py |
| REJECTED | CORE-7 | P3 | Uncached GPU probes on the fallback path | 0.083 us per probe |
| DONE | CORE-8 | P3 | Object-column inf scan runs a Python per-cell loop on any non-string object column | int/bool object columns skip the scan |
| DONE | CORE-9 | P3 | `_check_fit_footprint` calls `psutil.virtual_memory()` directly, not the cheap probe | shared RAM probe |
| REJECTED | CORE-10 | P3 | Per-call psutil `cpu_count` in resolver helpers | 2.5 to 4.9 us per call |
| DONE | CORE-11 | P3 | Recipe replay wraps the caller's ndarray in a DataFrame per transform | pandas 3 copied the ndarray: 1.47 s to 0.0007 s per transform |
| DONE | GPU-1 | P2 | Device argsort of 2-D blocks is a Python loop of one cupy sort per vector | 353ed9e70, fa777a48a: fused packed argsort, 243.2 s on against 255.5 s off (100000 x 1000, two runs each), nvprof counters at the bandwidth floor |
| DONE | GPU-2 | P2 | Raw cupy sorts bypass the OOM guard; redundant int64 copy and a per-call recomputed sort | guarded wrappers, test added |
| DONE | GPU-3 | P2 | Two device-to-host syncs per column block where the comment promises one | 3b6dacfc9: ok flags and level counts read back in one transfer |
| REJECTED | GPU-4 | P2 | Pool cache released on every call; the bootstrap walk re-uploads the matrix the tied path already holds on the device | upload_block already used, claim refuted by reading |
| DONE | GPU-5 | P3 | Per-sub-block allocations in the tied replicate loop | buffers reused per block; test counts allocations |
| REJECTED | GPU-6 | P3 | Launch geometry hard-coded behind `launch-ok` markers | 256 vs 128 threads: 2% slower |
| DOC | GPU-7 | P3 | Docstring contradicts the default of the free-VRAM floor | docstring fixed, test added |
| REJECTED | GPU-8 | P2 | Device routes decided by env-only switches or constants without a KTC entry | every switch already carries its measured loss in source |
| DONE | GPU-9 | P3 | Unmeasured small-n fallback thresholds in the bootstrap/KSG family | tied floor 30000 to 10000 by sweep; ksg_cd not re-measured |
| DONE | GPU-10 | P3 | Per-call `cp.asnumpy` of a redo block inside the column loop | redo sums read in one transfer after the loop; raw variant reads sums and flags together; test added |
| FUTURE | HOST-1 | P2 | JMIM host score is a Python loop of njit calls per (candidate, reference) | device twin is the route at 100000 rows (KTC); host loop off the critical path |
| DONE | HOST-2 | P2 | KSG missing-value path copies the whole row block per column | single-column gather, bit-identical test; only frames with NaN |
| REJECTED | HOST-3 | P3 | pair-setup unary loop: per-call dispatch imports and strided column writes | strided fill 0.10 s once; transpose costs the same |
| DONE-PART | HOST-4 | P2 | permutation labels materialised as `(K, n)` int64 with a double copy | redundant copy removed; K is n_permutations (at most 200, 160 MB worst case), not 1000; narrowing FUTURE |
| REJECTED | HOST-5 | P2 | discretiser prange over columns writes interleaved column slices | 8% / 2.6% on transposed write, sort dominates |
| DONE-PART | HOST-6 | P2 | copula residual columns: scipy rank and numpy bins per column, y re-ranked per column | y rank memoised per NaN pattern (4 columns sharing a pattern: one y rank), test added; the per-column rank and bin count stay on scipy/numpy, loop reached only by NaN columns, no profile shows it |
| REJECTED | HOST-7 | P3 | kernel-tuning lookup per raw pair, not memoised per (n, K) | 17.9 us per call |
| DONE | HOST-8 | P3 | float64 scalar division in the float32 materialise kernel | device kernels: op 3 correctly rounded float quotient (bit-equal), op 8 in single precision (within one ulp); fit 100000 x 500 selects the same 3 columns, 124.9 s against 140.0 s, GPU 34.8 against 31.5 percent; host njit kernel unchanged |
| DONE | HOST-9 | P3 | bootstrap fallback re-gathers the resample for each scorer | one gather per draw |
| REJECTED | HOST-10 | P3 | njit kernel defined inside a lazy getter, with fastmath | NaN propagates as numpy; cache reused |
| REJECTED | HOST-11 | P3 | `_xi` and `_copula` per-block Python loops | note only, nothing to measure |
| REJECTED-PRIOR | ORCH-1 | P2 | Critical path: early_a runs alone, then the dominance gate, then the three later cascades; the planner never sees early_a | four-way run measured 315.4 s against 252.7 s on the 4 GB card (3e0a33e92); a single planned early_a instance is still open as a separate bench |
| DONE | ORCH-2 | P2 | Per-pair Python loop in the prevalence debias, once per FE step | 3b6dacfc9: vectorised under-sample guard, test_undersample_guarded_bias.py |
| REJECTED | ORCH-3 | P2 | Whole-frame copies and column-at-a-time DataFrame inserts in the FE materialise path | py-spy: the named insert sites are 0 to 1 samples of 4336; pandas block manager 2.35 percent in total |
| REJECTED | ORCH-4 | P2 | Fixed per-call overhead on small fits: planner solve, machine probe, thread pools | A/B 10000 x 5: planner on 21.2 s, off 21.1 s |
| REJECTED | ORCH-5 | P3 | Dominance check on the serial path at 100k rows scores every column at full length | 0.60 s total, screen would save ~0.2 s |
| REJECTED | ORCH-6 | P3 | Full-matrix code copy in every materialise call | 36 ms per 100 MB append, 4 sites |
| REJECTED | ORCH-7 | P2 | Serial host phases between the hybrid lanes and the group-2 stages | g2 phases ~1 s; the gap is planner waves |
| FUTURE | ORCH-8 | P3 | Process-wide edge-job count without a lock on the read | semantics of the count need a decision |
| DONE | ORCH-9 | P3 | Stage-state merge uses O(n*m) identity-or-equality scans | 38 ms to a set lookup for name lists |
| FUTURE | ORCH-10 | P3 | `plan_stage_waves` fallback is reachable only with the planner off | waits for ORCH-1 |
