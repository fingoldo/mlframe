# `_fe_auto_escalation_proposers_twin_gpu` (GPU twin of ``_fe_auto_escalation_proposers._heldout_abs_corr``: the absolute correlation of a candidate with the held-out target.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `heldout_abs_corr_backend` (1000000 rows)

Device 4.32 ms per call (call returns after the result copy to the host), host kernel 1.54 ms per call; host / device = 0.36.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.008    0.002    0.008    0.002 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.008    0.001    0.008    0.001 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.017    0.004 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_auto_escalation_proposers_twin_gpu.py:55(heldout_abs_corr_dev)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
        4    0.000    0.000    0.017    0.004 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ktc_entry.py:47(_sweep_device)
       24    0.000    0.000    0.000    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_auto_escalation_proposers_twin_gpu.py:67(<genexpr>)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `abs_corr_sums_double` | 10 | 560.30us | 17.5 % |
| `[CUDA memcpy HtoD]` | 20 | 1.3196ms | 82.4 % |
| `[CUDA memcpy DtoH]` | 10 | 1.2090us | 0.0 % |
| `[CUDA memset]` | 10 | 592ns | 0.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `abs_corr_sums_double` | 0.785209 | 98.42% | 100.00% | 0.00% | 29.699GB/s | 715.92MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
