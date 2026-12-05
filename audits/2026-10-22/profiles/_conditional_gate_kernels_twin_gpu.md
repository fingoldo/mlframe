# `_conditional_gate_kernels_twin_gpu` (GPU twin of ``_conditional_gate_kernels.gate_mask``: fused (n, n_tau) block feats[i, j] = av[i] if cv[i] > taus[j] else av[i] * 0, one thread per output cell.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `gate_mask_backend` (1000000 rows)

Device 109.34 ms per call (call returns after the result copy to the host), host kernel 28.37 ms per call; host / device = 0.26.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.189    0.047    0.380    0.095 D:\Temp\wt2\src\mlframe\feature_selection\filters\_conditional_gate_kernels_twin_gpu.py:78(gate_mask_dev)
        4    0.179    0.045    0.180    0.045 {method 'get' of 'cupy._core.core._ndarray_base' objects}
       12    0.011    0.001    0.011    0.001 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.000    0.000 {built-in method numpy.empty}
        4    0.000    0.000    0.380    0.095 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ktc_entry.py:47(_sweep_device)
        4    0.000    0.000    0.000    0.000 D:\Temp\wt2\src\mlframe\feature_selection\filters\_device_blocks.py:46(item_blocks)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `gate_mask` | 10 | 2.9543ms | 6.3 % |
| `[CUDA memcpy DtoH]` | 10 | 41.298ms | 88.1 % |
| `[CUDA memcpy HtoD]` | 30 | 879.51us | 5.6 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `gate_mask` | 0.678598 | 99.22% | 72.37% | 99.78% | 7.9065GB/s | 50.526GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
