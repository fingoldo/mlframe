# _dcd_cmi_long_z_gpu.cmi_columns_shared_z_device (shared-Z conditional MI of the DCD member ranking and relevance, any width of Z), nvprof, GTX 1050 Ti (cc 6.1), 2026-11-27

Shape: 500000 rows, 30 conditioning columns of 10 bins, 1 target column, 1 or 12 candidates; `D:/Temp/exp/dcd_z_bench.py`, nvprof summary `D:/Temp/exp/prof_dcdz.py` (3 calls of 12 candidates).

Method: Z and (Y, Z) are melted once into dense class codes by packing columns into one 64-bit key while the product of widths stays below 2^60 and sorting (`cp.unique`) only then (3 sorts for 30 columns, not 30); the candidates go in blocks as the keys `column | class * bins + x` of one radix sort per block; with S(keys) = sum over distinct keys of c ln c the plug-in `I = (S(Z) + S(XYZ) - S(XZ) - S(YZ)) / n`. No table of classes x bins exists whatever the width of Z (the batched CUDA CMI keeps that table in shared memory and takes one conditioning column).

| metric | value |
|---|---|
| host loop (`_cmi_loop_shared_z`), 1 / 12 candidates | 3.3 / 3.7 s |
| device, 1 / 12 candidates | 0.23 / 0.33 s (14 / 11 times) |
| maximum difference to the host loop | 0.0 (and 1e-9 relative over Z widths 1, 2, 12, 24, mixed bin counts, 1-2 target columns in the equality test) |
| GPU time of the first version (30 sorts for the melts) | cub radix sort 33 percent, `cp.unique` inverse scatter / take 21 percent, copies 7 percent: the melt dominated, hence the packing |

Reading: after the packing the work is the sorts of the keys (the data itself, `n x candidates`) and the melts' three sorts; nothing in it waits on the host. KTC: `dcd_member_relevance_backend` (rows x candidates), device from the smallest swept size on this host. Wired into `batched_member_relevance` and into the two single-column relevances of `stage_relevance` (`_long_z_relevances`).
