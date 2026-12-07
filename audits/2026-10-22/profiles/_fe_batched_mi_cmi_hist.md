# `_fe_batched_mi_cmi_hist.py`: byte-code shared-memory joint histogram (v2, v3, v4)

Host GTX 1050 Ti (sm_61, 6 SMs), 2026-12-07, workload of the device JMIM score: 100000 rows x 150 candidate columns x 40 references, 10 x 10 cells, uint8 codes
(`src/mlframe/feature_selection/_benchmarks/profiling/jmim_device_bench.py`). nvprof on this host; counters from `--metrics`.

## v2 (before)

| quantity | value |
|---|---|
| kernel time per launch | 771 us (320 launches = 90% of the device time of the call) |
| achieved occupancy | 0.96 |
| SM efficiency | 87% |
| IPC / issue slot use | 2.68 / 65% |
| stalls | 70% memory dependency (data request), 12% execution dependency, 4% instruction fetch, 1.6% sync |
| global load efficiency / transactions per request | 37% / 10 |
| DRAM read throughput | 38 GB/s of about 112 |
| warp execution efficiency | 94% |

Reading: not occupancy, not divergence, not barriers; the threads wait for their loads (one row at a time per thread).

## Attempts

| version | change | kernel time per launch | verdict |
|---|---|---|---|
| v3 | per-column histograms padded to an odd stride (`cells | 1`), against the 4-way bank conflict of 100-cell columns | 771 us | no change; kept as a selectable version (`MLFRAME_HIST_SMEM_VARIANT=v3`) |
| v4, 4 rows in flight | loads of codes and target for several rows before the atomics | 633 us | -18% |
| v4, unroll 2 / 4 / 8 / 16 | whole device call 83 / 89 / 86 / 96 ms | | 2 is best, 16 loses (register pressure) |

`MLFRAME_HIST_SMEM_V3=0` keeps v2. The device JMIM call (whole function, warm, synchronized): 119 ms before, 83 ms after (also the candidate columns now go up as rows and are transposed on the card, and the joint codes with y of a chunk of references are built in two launches).
Counts equal a host bincount in `tests/feature_selection/gpu/test_hist_u8_variants_agree.py` (tails, odd and even cell counts, partly filled column tile).

Not tried: a row-major candidate layout so a warp reads 128 contiguous bytes of one column (the loads here are 32 bytes of one row; transactions per request 10 suggests the unaligned row stride, K = 150, costs an extra sector per row).
