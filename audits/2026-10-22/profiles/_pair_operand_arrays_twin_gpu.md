# `_pair_operand_arrays_twin_gpu` (GPU twin of ``_pair_operand_arrays.pair_operand_arrays``: the ``(pair_a, pair_b)`` operands of every ``i < j`` pair over ``k_vars``, in)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `pair_operand_arrays_backend` (4000 rows)

Device 184.80 ms per call (call returns after the result copy to the host), host kernel 35.88 ms per call; host / device = 0.19.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.192    0.024    0.192    0.024 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.151    0.038    0.151    0.038 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\shape_base.py:372(stack)
        4    0.062    0.015    0.407    0.102 D:\Temp\wt2\src\mlframe\feature_selection\filters\_ktc_entry.py:47(_sweep_device)
        4    0.001    0.000    0.001    0.000 {built-in method cupy._core.core.array}
        4    0.000    0.000    0.195    0.049 D:\Temp\wt2\src\mlframe\feature_selection\filters\_pair_operand_arrays_twin_gpu.py:70(pair_operand_arrays_gpu)
        4    0.000    0.000    0.345    0.086 D:\Temp\wt2\src\mlframe\feature_selection\filters\_pair_operand_arrays_ktc.py:42(_dev)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `pair_operands` | 10 | 4.8317ms | 11.8 % |
| `[CUDA memcpy DtoH]` | 20 | 18.107ms | 88.2 % |
| `[CUDA memcpy HtoD]` | 10 | 11.900us | 0.0 % |

Launches per call: 1.0 kernel launches (10 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `pair_operands` | 0.922503 | 99.95% | 84.57% | 100.00% | 1.9382GB/s | 25.076GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
