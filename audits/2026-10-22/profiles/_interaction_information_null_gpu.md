# `_interaction_information_null_gpu` (permutation null of the pair interaction information, the floor of `pooled_pair_ii_null_floor`)

Measured 2026-12-11, GTX 1050 Ti (4 GB, sm_61), SM clock 1721 of 1911 MHz, memory 3504 MHz, 72-79 C, no throttle reason. The input is the call captured from a 100000 x 500 `fit_transfers` fit: 100000 rows, 15 pool columns, 61 pairs, at most 30 bins per column, a binary target, 25 shuffles (pair table up to 1800 cells).

## Why

The host floor ran one parallel njit pass (`_best_pair_ii`) per shuffle: the plug-in MI of every pool column against the shuffled target, then the joint MI of every pair. The GPU sat idle for the whole call (a 0.7 s stretch of GPU idle at t=75 s in the idle-sampler profile of that fit). The device route scores every shuffle in two launches: `ii_col_mi*` (one block per column and shuffle) and `ii_pair*` (one block per pair and shuffle), each counting its table in shared memory with integer atomics; one reduction takes the per-shuffle maxima.

## Timings (interleaved, warmed, synchronized, 7 rounds)

| route | min | median |
|---|---:|---:|
| host njit loop (`_null_host`) | 139.3 ms | 145.6 ms |
| `v1` (int32 operands, thread-0 epilogue) | 64.4 ms | 64.7 ms |
| `i8` (byte operands, 4-byte loads) | 63.4 ms | 64.1 ms |
| `pe` (`i8` plus block epilogue, class shares passed in) | 9.8 ms | 10.6 ms |

The host timing ran beside a CPU-bound test suite and may be inflated; the device rows are not affected by it. All routes agree with the host to 1e-17 (`v1` and `i8` bit-identical to each other).

## nvprof, GPU summary of one call

| | `v1` | `i8` | `pe` (first) | `pe` (class shares passed) |
|---|---:|---:|---:|---:|
| pair kernel | 58.8 ms | 57.9 ms | 5.76 ms | 4.00 ms |
| column kernel | 1.95 ms | 1.13 ms | 0.51 ms | 0.51 ms |
| host-to-device copies | 3.6 ms | | 4.0 ms | 4.0 ms (16 calls: 1.5 MB of codes, 2.5 MB of shuffles as bytes) |

## nvprof metrics of the pair kernel

| | `v1` | `i8` | `pe` (first) | `pe` (final) |
|---|---:|---:|---:|---:|
| achieved occupancy | 0.26 | 0.22 | 0.53 | 0.53 |
| warp execution efficiency | 48.9 % | 33.4 % | 94.6 % | 98.8 % |
| execution-dependency stalls | 73.0 % | 89.4 % | 33.7 % | 46.5 % |
| synchronization stalls | 1.2 % | 1.0 % | 38.6 % | 9.5 % |
| memory-dependency stalls | 22.6 % | 7.2 % | 22.1 % | 31.2 % |
| global load efficiency | 99.9 % | 99.6 % | 99.7 % | 99.7 % |
| double-precision efficiency | 1.9 % | 2.0 % | 20.8 % | 26.6 % |

Reading: in `v1` and `i8` thread 0 walked the whole table (up to 1800 cells, a double `log` each) while the other threads of the block waited and the block held its slot, hence the low warp efficiency and occupancy; byte loads changed nothing because the loads were never the limiter. `pe` spreads the epilogue over the block (each thread a set of table rows, a warp-shuffle reduction of the MI and the occupied count). Its first form still summed the class marginals with `k_y` threads walking the table behind a barrier (38.6 % synchronization stalls); a shuffle keeps the class counts, so the shares are the same for every block and are now passed in (`count * inv_n`, exactly the host's value).

Registers: `ii_col_mi_pe` 40, `ii_pair_pe` 42, no local memory (no spill), 896 bytes of static shared memory plus the dynamic table.

Not pursued: the remaining double work is one `log` per occupied cell; a single-precision log would move the floor by more than the parity tolerance (1e-9), and the kernel time (4.5 ms) is already level with the upload.

## Backend choice

KTC entry `pair_ii_null_maxes_backend` in `_interaction_information_ktc.py` (host njit loop against the device route, swept at 10000 / 100000 / 1000000 rows in every placement). The caller builds the `(shuffles, rows)` label block only when the cache picks the device, so the host route allocates nothing new.
