# `_orthogonal_elastic_net_gram_twin_gpu` (GPU twin of the O(n p) part of the lasso / elastic-net pre-selection: scrub, centring, z-scoring and the Gram products of the stacked design.)

Measured 2026-12-06, GTX 1050 Ti (4 GB, 112 GB/s, sm_61, 68 C, 1721 MHz SM clock), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep design (standard normal with non-finite
values and a constant column, one binary target) at 100000 rows x 200 columns.

## Entry `elastic_net_abs_coef_backend` (100000 rows x 200 columns)

Host (numpy scrub and z-score, njit Gram coordinate descent) 0.464 s per call, device 0.053 s per call (host-in, host-out, the float64 design uploaded once, the (p, p) Gram returned); host / device = 8.8. At 100000 x 50: 0.120 / 0.016 s;
100000 x 500: 1.312 / 0.146 s; 400000 x 100: 0.960 / 0.107 s. Largest absolute difference of the coefficients 3.3e-8 to 1.8e-6 (float32 Gram, float64 accumulation across blocks).

### cProfile (main thread, 4 calls after warm-up)

```
1493 function calls in 0.220 seconds

   Ordered by: internal time
   List reduced from 93 to 7 due to restriction <7>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.145    0.018    0.145    0.018 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.066    0.008    0.066    0.008 {built-in method cupy._core.core.array}
        4    0.004    0.001    0.220    0.055 D:\Temp\wt2\src\mlframe\feature_selection\filters\_orthogonal_elastic_net_gram_twin_gpu.py:54(standardized_gram)
       20    0.001    0.000    0.001    0.000 {method 'astype' of 'cupy._core.core._ndarray_base' objects}
        8    0.001    0.000    0.001    0.000 {built-in method cupy._core._routines_linalg.matmul}
       12    0.000    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
        4    0.000    0.000    0.000    0.000 {method 'mean' of 'cupy._core.core._ndarray_base' objects}
```

The device-to-host reads are the waits for the queued kernels (the call returns after the Gram copy), not copy time; the upload is the `array` row.

### nvprof, GPU summary (1 timed call, 100000 x 200)

| | calls | time | share |
|---|---:|---:|---:|
| `[CUDA memcpy HtoD]` (152.6 MB float64 design, pinned staging at 5.9 GB/s) | 2 | 26.05 ms | 67.3 % |
| `maxwell_sgemm_128x64_nt` (Gram, 200 x 100000 x 200) | 1 | 6.11 ms | 15.8 % |
| `elastic_net_z` (scrub + centre + float32 cast, one pass) | 1 | 3.02 ms | 7.8 % |
| `elastic_net_sum` (column sums of the scrubbed design) | 1 | 2.26 ms | 5.8 % |
| `gemv2N_kernel` (Z^T y) | 1 | 1.02 ms | 2.6 % |

Launches per call: 15 kernel launches (5 above, the rest are (p,)-sized cupy elementwise operations of a few microseconds each).

What the profile changed (first version -> this one, device time per call at 100000 x 200): the scrub, centre, scale and cast were five cupy passes over the design (59 ms of device time); one fused `elastic_net_z` kernel replaced them and the
scrubbed float64 copy of the design is no longer written (device bytes per cell 20 -> 12). The variance pass (`elastic_net_ssd`, 4.7 ms, 31 GB/s read, multiprocessor activity 77 %, double-precision arithmetic on a card with 1/32 double rate)
was removed: the diagonal of the centred Gram is n times each variance, so the z-scoring is applied in Gram space. 59 ms -> 38.7 ms of device time, 0.080 s -> 0.053 s wall.

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `maxwell_sgemm_128x64_nt` | 0.249 | 99.70% | 99.92% | 99.86% | 14.8 GB/s | 1.6 GB/s |
| `elastic_net_z` | 0.822 | 95.76% | 100.00% | 98.09% | 58.8 GB/s | 29.0 GB/s |
| `elastic_net_sum` | 0.292 | 98.64% | 100.00% | 100.00% | 68.2 GB/s | 0.2 GB/s |
| `gemv2N_kernel` | 0.617 | 81.35% | 97.47% | 100.00% | 72.9 GB/s | 0.4 GB/s |

Reading: `elastic_net_z` moves 88 GB/s of the card's 112 GB/s, one pass, loads and stores coalesced: at its memory bound. The sgemm is compute-bound (86.5 % of the single-precision peak in the first run; occupancy 0.25 is normal for a
128 x 64 tile). `elastic_net_sum` reads at 68 GB/s with 7 blocks on 6 multiprocessors (cupy's reduction launch), 61 % of the bandwidth; a hand-written column-sum kernel could reach about 100 GB/s and save about 1 ms of 38.7, which is
not taken (the copy is 67 % of the device time and is the float64 design's size). Not taken either: a float32 upload (halves the copy) because a column with a large offset loses its digits in float32.
