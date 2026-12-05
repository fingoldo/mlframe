# Fused honest null: per-phase profile and the two fixes

Kernel `honest_null_fused` (`_mdlp_oos_honest_null_twin_gpu.py`), one block per (permutation, column). `HN_STOP=k` builds a variant that ends after phase k (`_kernel(cp, stop=k)`); a phase costs the difference of two builds. Case: the KTC sweep input (3 continuous columns, one with a tied 0.1 grid, one fixed column, 64 permutations, 3 classes), GTX 1050 Ti, 3 timed calls after one warm-up; single-build noise is about 10 ms, so the table is read at that resolution.

## The earlier verdict is out of date

`audits/2026-12-04/profiles/twin_wiring_candidates.md` records the fused twin as 8x to 36x slower than the host (n = 100000: 196 ms host, 7094 ms twin). That was the sort-based kernel. With the radix selection of the holdout and the pre-sorted column order the twin is faster than the host, and `_honest_mdlp_null.py:351` already routes to it when the KTC picks the device:

| Rows | Host kernel | Fused twin before | Fused twin now |
|---|---|---|---|
| 5000 | 18 ms | 11 ms | 11 ms |
| 20000 | 91-99 ms | 40 ms | 38-42 ms |
| 50000 | 314 ms | 117 ms | |
| 100000 | 590-650 ms | 278 ms | 190-226 ms |

## Phases at 100000 rows

| Phase | Before | After |
|---|---|---|
| holdout hash keys + 8-pass radix select of the holdout | 84 ms | 75-80 ms |
| holdout gather | 8 ms | 3-6 ms |
| train-row compaction in column order | about 85 ms | 40-54 ms |
| tie ordering by class | about 80 ms | 0-4 ms |
| MDLP recursion + cut sort | 22 ms | 15-40 ms (build noise) |
| edges, codes, MI | 5 + 3 ms | 3-13 ms |

## Fixes

- Train-row compaction: each thread walked a private chunk of `ordT` (lanes 400 elements apart, so every load was its own transaction). Now tiles of `blockDim.x` consecutive positions: a lane reads one position, `__ballot_sync` ranks the kept rows inside the warp, the warp counts give the offsets in the tile, two barriers per tile.
- Tie ordering: a run of equal values was counted and rewritten by the one thread that found its start, so a column rounded to a 0.1 grid (runs of about 1500 rows) left 60 threads working and the rest idle; the run end was found by a linear walk. Runs of 256 rows or more are queued (in the block's `mbuf` scratch) and ordered by the whole block (class counts by atomics, then every thread writes its positions); the run end is found by bisection.

The earlier forms stay behind `_kernel(cp, reference=True)` (`HN_COMPACT_ROWS`, `HN_TIES_SERIAL`); a test compares both on plain and tie-heavy columns: plain and corrected null MI and every cut are equal.

## Correction (2026-12-05)

The per-phase table above came from stop-k builds. Those builds are contaminated: the fixed-column blocks run the whole kernel whatever the stop, so the 75-80 ms attributed to the radix select is wrong. Measured by isolating the phase, the radix select costs 2-3 ms of about 182 ms at 100k rows. Replacing it with fewer, wider passes would save almost nothing and is dropped.

## Shared-memory contingency, tried and rejected

Counting the (bin, class) contingency of the codes/MI phase by shared-memory atomics (table up to 2048 ints, edge list up to 512 values) gave identical output (same md5 of the result) but was slower: 200 ms against 182 ms at 100k rows, 36 ms against 32 ms at 20k rows (median of 7 calls, same session). The patch is kept in `honest_null_shared_table_attempt.patch`; the kernel is unchanged.

## Left

The phases of the hot path have not been re-attributed with a clean method (profile with nvprof per-kernel counters on the whole call, not stop-k builds).
