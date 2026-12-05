# `_wavelet_basis_fe_recipes_twin_gpu` (GPU twin of ``_wavelet_basis_fe_recipes._heldout_r2``: the squared Pearson correlation of a leg with the target on the ``%3`` held-out stride.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `wavelet_heldout_r2_backend` (1000000 rows)

Device 5.93 ms per call (call returns after the result copy to the host), host kernel 2.02 ms per call; host / device = 0.34.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        4    0.018    0.005    0.018    0.005 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        8    0.004    0.000    0.004    0.000 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.023    0.006 D:\Temp\wt2\src\mlframe\feature_selection\filters\_wavelet_basis_fe_recipes_twin_gpu.py:99(heldout_r2_dev)
        8    0.000    0.000    0.000    0.000 {method 'ravel' of 'cupy._core.core._ndarray_base' objects}
        4    0.000    0.000    0.023    0.006 D:\Temp\wt2\src\mlframe\feature_selection\filters\_wavelet_basis_fe_recipes_ktc.py:57(_dev)
       16    0.000    0.000    0.000    0.000 <frozen os>:674(__getitem__)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `heldout_r2_float` | 10 | 3.7218ms | 73.3 % |
| `[CUDA memcpy HtoD]` | 20 | 676.08us | 26.6 % |
| `[CUDA memcpy DtoH]` | 10 | 963ns | 0.0 % |
| `[CUDA memset]` | 10 | 601ns | 0.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `heldout_r2_float` | 0.031242 | 16.65% | 33.33% | 25.00% | 5.6761GB/s | 3.0345MB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
