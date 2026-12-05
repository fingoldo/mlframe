# `_class_encoding_twin_gpu` (GPU twin of ``info_theory._class_encoding.joint_freqs_2var`` and ``joint_entropy_2var``: the joint histogram of a column pair, its normalised non-empty frequencies, and the joint entropy.)

Measured 2026-12-04, GTX 1050 Ti (4 GB, 112 GB/s, sm_61), one entry per kernel-tuner entry that dispatches to this module; the inputs are the entry's own sweep inputs at its largest swept row count.

## Entry `joint_entropy_2var_backend` (4000000 rows)

Device 1.45 ms per call (call returns after the result copy to the host), host kernel 6.32 ms per call; host / device = 4.37.

### cProfile (main thread, 4 calls after warm-up)

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        8    0.004    0.000    0.004    0.000 {method 'get' of 'cupy._core.core._ndarray_base' objects}
        4    0.001    0.000    0.007    0.002 D:\Temp\wt2\src\mlframe\feature_selection\filters\_class_encoding_twin_gpu.py:143(joint_entropy_2var_dev)
        4    0.000    0.000    0.006    0.001 D:\Temp\wt2\src\mlframe\feature_selection\filters\_class_encoding_twin_gpu.py:124(_counts)
       12    0.000    0.000    0.000    0.000 {method 'memset_async' of 'cupy.cuda.memory.MemoryPointer' objects}
       12    0.000    0.000    0.001    0.000 D:\ProgramData\anaconda3\Lib\site-packages\cupy\_creation\basic.py:231(zeros)
        4    0.000    0.000    0.000    0.000 D:\ProgramData\anaconda3\Lib\site-packages\numpy\core\function_base.py:24(linspace)
```

### nvprof, GPU summary (10 calls: 2 warm-up, 4 timed, 4 under cProfile)

| | calls | avg | share |
|---|---:|---:|---:|
| `cupy_copy__int32_int32` | 1 | 11.717ms | 29.5 % |
| `joint_counts_cm` | 10 | 683.39us | 17.2 % |
| `joint_entropy_reduce` | 10 | 4.3390us | 0.1 % |
| `[CUDA memcpy HtoD]` | 1 | 21.122ms | 53.1 % |
| `[CUDA memset]` | 30 | 589ns | 0.0 % |
| `[CUDA memcpy DtoH]` | 20 | 729ns | 0.0 % |

Launches per call: 2.1 kernel launches (21 over 10 calls; the copies are listed above).

### nvprof metrics of the kernels (replayed, 1 timed call)

| kernel | achieved occupancy | multiprocessor activity | global load efficiency | global store efficiency | device-memory read throughput | device-memory write throughput |
|---|---:|---:|---:|---:|---:|---:|
| `joint_entropy_reduce` | 0.123508 | 10.02% | 100.00% | 25.00% | 447.18MB/s | 73.392MB/s |
| `joint_counts_cm` | 0.729358 | 97.98% | 100.00% | 0.00% | 44.777GB/s | 0.9875GB/s |
| `cupy_copy__int32_int32` | 0.850512 | 99.41% | 12.50% | 99.36% | 81.019GB/s | 10.302GB/s |

Device peak 112 GB/s (GTX 1050 Ti, sm_61).
