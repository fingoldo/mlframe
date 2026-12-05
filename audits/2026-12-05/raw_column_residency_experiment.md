# Keeping the raw columns resident through one fit (100000 x 1000, default, GTX 1050 Ti)

Question: upload a block of raw columns once and run every kernel on it for the rest of the fit.

Measured with `fit_transfers.py` (H2D / D2H per calling site), selection [2, 3, 4] in every run.

| Run | H2D calls | H2D GB | D2H GB | Out-of-memory errors | Wall |
|---|---:|---:|---:|---:|---:|
| per-column uploads (before) | 27461 | 12.8 | 1.02 | 0 | 301 s (profiler run) |
| block uploads of the cache misses (`resident_operands`) | 15338 | 13.3 | 1.02 | 0 | 221 s |
| + entry cap 1500 (`MLFRAME_FE_RESIDENT_MAX_ENTRIES`) | 16392 | 12.5 | 1.38 | 2 | 239 s |
| + entry cap 1500, cache in its own pool (`MLFRAME_FE_RESIDENT_OWN_POOL=1`) | 18555 | 12.6 | 1.02 | 0 | 243 s |

* With the larger cap the 400 MB of columns sit in the stage pool (limit 562 MB) and the plug-in MI of quantile codes fails with an out-of-memory error and falls back to the host (D2H up 0.36 GB).
  With the cache allocated from a pool of its own the errors are gone.
* The bytes hardly move (13.3 to 12.6 GB): the big sites (ksg block sums, bootstrap rank walk, fleuret, partition edges and codes, unified gate, hermite heavy tail, the strict-resident MI of a stacked
  host matrix) build their host matrix from X afresh and call `cp.asarray` directly, so the operand cache is not asked. Keying them by content would cost as much as the upload: xxh3 over a strided
  400 KB column is about the price of copying it, and a 400 MB matrix uploads in 0.1 s (4 GB/s). Only a key by (frame, column name), plumbed from the FE entry to each site, removes those bytes.
* A stage-major reorder (all kernels on one block, then the next) does not exist as such: the families run in sequence on each other's outputs (selected set, candidates, codes), and some of the
  inputs are not raw (ksg works on the noised and scaled matrix, partition on codes).
* Wall differences between the rows are inside the run-to-run noise of about 15 s.

Kept: the block upload of cache misses (calls halved, in-call seconds 12.7 to 11.6). The entry cap and the own pool stay as opt-in switches, off by default.
