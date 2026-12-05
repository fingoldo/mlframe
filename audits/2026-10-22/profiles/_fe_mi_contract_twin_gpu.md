# `_fe_mi_contract_twin_gpu` (GPU twin of ``_fe_mi_contract.quantize_mi_tiebreak`` applied elementwise: snap MI values to the tiebreaker grid.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `quantize_mi_tiebreak_backend` (4000000 rows)

Device 23.25 ms per call (call returns after the result copy to the host), host kernel 7.56 ms per call; host / device = 0.33.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.069    0.017    0.069    0.017 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.052    0.013    0.052    0.013 {built-in method cupy._core.core.array}
        4    0.001    0.000    0.053    0.013 D:\Temp\wt2\src\mlframe\feature_selection\filters\_fe_mi_contract_twin_gpu.py:52(quantize_mi_tiebreak_dev)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:13(empty)
        4    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.122    0.031 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ktc_entry.py:47(_sweep_device)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `quantize_mi_double` | 10 | 1.1728ms | 7.8 % |
| `[CUDA memcpy DtoH]` | 10 | 8.4720ms | 56.2 % |
| `[CUDA memcpy HtoD]` | 10 | 5.4263ms | 36.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `quantize_mi_double` | 0.898835 | 99.40% | 100.00% | 100.00% | 28.044GB/s | 26.801GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
