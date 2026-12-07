# CMI permutation null: host table draw vs device conditional null (2026-12-02)

Card: GTX 1050 Ti, 4 GB. Script: D:\Temp\exp\null_cmp2.py. 200 permutations per call, synchronised device timing, warm-up call excluded.

| n rows | host StratifiedNull (table draw) | device conditional_perm_null_gpu |
|---|---|---|
| 10000 | 4.6 ms | 48.9 ms |
| 100000 | 7.4 ms | 105.9 ms |

Both give a null mean of the same order (host 0.00140 / 0.00009; device 0.00039 / 0.00008), i.e. the same distribution, different stream.

Reading: on this card the device null loses about 10x at these sizes (per-call H2D of the order and rank arrays plus launch latency). The tuner entry cmi_perm_null_backend staying on host is supported by this measurement.

Consequence for the full-GPU goal: a per-call device twin is not faster. The lever is batching: the 1425 host calls in one fit (cProfile, 2.05 s tottime) are about 1.4 ms each, so one device pass over all of them would amortise the latency. Not yet implemented.
