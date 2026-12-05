# StratifiedNull call profile inside the 10000x5 fit (2026-12-02)

Script: D:\Temp\exp\null_shapes.py (wraps StratifiedNull.chunk, runs x10k5.py twice: warm-up fit and timed fit).

- calls: 2004 over the two fits (about 1002 per fit)
- total: 3.35 s over the two fits (about 1.7 s per fit, roughly 6% of the ~27-31 s wall)
- median per call: 1.39 ms, max 48 ms
- dominant shapes: (10,10) margins in 581 calls, (15,15) in 66, (30,15) in 35, (262,3) in 31

Reading: the calls are many and small. The synthetic benchmark (4.6 ms per 200 permutations) used an 8x6 table with 20 strata and is not representative of the fit's shapes; the per-call cost here is about 1.4 ms.

Consequence: batching these calls into one pass saves at most about 1.7 s per fit, which is a small part of the 26 s gap to the 1 s target. It is not the critical lever. Priority moves to the credit target choice (6.2 s wall, its dry runs run on worker threads) and score_one_pair.
