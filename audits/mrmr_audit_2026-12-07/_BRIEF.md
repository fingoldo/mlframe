# mrmr_audit_2026-12-07 — audit brief (shared by all agents)

Fresh read-only audit of the MRMR module surface against git `6ddfc01fe`, with the emphasis on SPEED of `MRMR.fit`
(and `transform`). Prior waves: `audits/mrmr_audit_2026-09-14/` (its `_BRIEF.md` holds the full ground rules, severity
scale and check list; read it first and follow it), earlier `-07-*` waves, and the profiling record in `CLAUDE.md`,
`CUDA.md`, `NUMBA.md`. Never re-raise a finding already dispositioned there (grep `_DISPOSITIONS.md` / `_TRACKER.md`
of the earlier waves and `bench-attempt-rejected` notes at call sites before reporting).

## Measured facts to build on (do not re-measure; use them to aim)

- `fit_transfers.py 100000 1000` (default families): wall 250 s, GPU mean 37.6 %, idle share 37 %; H2D 3.78 GB, D2H 2.08 GB.
  Every transfer site above 0.1 s or 100 MB is already at its floor (frame upload, cell export to the host frame).
- py-spy `--gil` of that fit: no single GIL holder above 1.4 % of samples; cupy sort/argsort 6.7 % in total across
  `_bootstrap_rank_mi_tied_gpu`, `_orthogonal_xi_gpu`, `_ksg_cd_gpu`, quantile codes; the rest is spread over many host phases.
- Stages: `early_a_part1_variants_and_gre` 85 s, `hybrid_variants` 84 s, `cascade_mid_a` 51 s, `cascade_mid_b` 42 s, `fe_step` 54 s
  (`check_prospective_pairs` 20 s). The stages run concurrently under `_fe_stage_planned`; 5 of 8 cores are idle, GPU about 50 % busy while a stage runs.
- 4 GB VRAM card: stage pools are limited (615 MB class); four-way stage concurrency ran 315 s against 252 s sequential (out of memory, more H2D).
  torch.sort as the device sort backend was slower in a full fit (334 s vs 253 s). Keeping the 1.7 GB cell matrix resident does not fit.
- `fit_transfers.py 10000 5`: wall 21 s, GPU 10 %, `fe_step` 9.8 s on CPU, numba cache loading about 18 % of GIL samples, otherwise diffuse.
- Rules of this repo for a valid perf finding: grep the code for `@njit`, `parallel=True`, `prange`, `cuda.jit`, `cupy`,
  `kernel_tuner` / `KernelTuningCache` BEFORE saying something is slow or "not accelerated"; never state a speedup you did not
  measure (give a concrete bench plan with the bench file name); GPU work follows `CUDA.md` (coalescing, launch geometry,
  KTC after profiling); no extra VRAM; float32 by default; selection equivalence matters, bit identity does not.

## What to deliver

Findings ranked by expected wall-clock gain on the 100000 x 1000 fit and on small fits (10000 x 5), each with `file:line`,
the code fact, the mechanism, the regime, a concrete fix, a bench or test to prove it. Include correctness / silent-failure /
memory / concurrency findings you meet on the way (same format as the 2026-09-14 brief). Report EVERY finding including P3.
Each finding line carries `- **Disposition**: OPEN`.

## Output

Write ONLY your own file `audits/mrmr_audit_2026-12-07/<your-cluster>.md` in the format of the 2026-09-14 brief
(findings `<CLUSTER>-<n>` most-severe first, plus Proposed tests, Prior-wave findings touching the cluster, Verified-clean).
READ-ONLY: no source edits, no test runs beyond a couple of tiny targeted checks (one worker, no xdist, no full suites,
`OMP_NUM_THREADS=2`). Zero hallucination: every claim needs `file:line` and a quoted or precisely described fact; say "unverified" when unsure.
