# `_batch_mi_noise_gate_kernels_twin_gpu` (GPU twin of ``_batch_mi_noise_gate_kernels.gate_from_mi``: per-column permutation fail count and the accept rule that zeroes a column whose count reaches max_failed; one block per column.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `gate_from_mi_backend` (100000 rows)

Device 14.34 ms per call (call returns after the result copy to the host), host kernel 6.21 ms per call; host / device = 0.43.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.035    0.009    0.035    0.009 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.018    0.002    0.018    0.002 {built-in method cupy._core.core.array}
        4    0.003    0.001    0.058    0.014 D:\Temp\wt2\src\mlframe\feature_selection\filters\_batch_mi_noise_gate_kernels_twin_gpu.py:85(gate_from_mi_dev)
        4    0.000    0.000    0.058    0.015 D:\Temp\wt2\src\mlframe\feature_selection\filters\_batch_mi_noise_gate_ktc.py:27(_dev)
        4    0.000    0.000    0.000    0.000 {built-in method numpy.zeros}
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `gate_from_mi` | 10 | 2.6348ms | 28.1 % |
| `[CUDA memcpy HtoD]` | 20 | 3.3037ms | 70.5 % |
| `[CUDA memcpy DtoH]` | 10 | 127.88us | 1.4 % |
| `[CUDA memset]` | 10 | 9.1800us | 0.1 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `gate_from_mi` | 0.933822 | 99.03% | 25.00% | 23.23% | 19.419GB/s | 795.97MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
