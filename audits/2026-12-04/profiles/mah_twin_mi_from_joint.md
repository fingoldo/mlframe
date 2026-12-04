Written for: the maintainers reviewing the 24-hour CUDA kernel profiling task.

# mi_from_joint (_mah_twin_gpu.py), profile 2026-12-04

Kernel: one block, grid (1,), threads from threads_for(kernel, Kx*Ky) (96 for 64x16). Marginals by integer atomics, MI by block reduction.

## nvprof counters (64x16 joint, n=10000, 20 calls)
- avg kernel time 25.27 us, 82.9% of GPU time in that run
- achieved_occupancy 0.0468, sm_efficiency 15.3%, gld_efficiency 97.6%, gst_efficiency 96.4%

Single block on 1 of 6 SMs. The kernel is not the wall-time bottleneck (see breakdown).

## Wall-time breakdown (64x16, n=10000, median, per call, before the change)
- H2D upload (cp.asarray of the table): 83 us
- scratch allocations (3x cp.zeros): 67 us
- kernel launch + sync: 60 us (kernel itself ~25 us)
- D2H download (out.get): 33 us
- full mi_from_joint_dev call: 300 us

## Change
Scratch buffers cached per (Kx, Ky) in _scratch(); the kernel zeroes the marginals itself, so reuse is safe. Result is unchanged (abs diff to host plug-in MI 7e-18).

## Timing after the change (median wall, device vs host numpy plug-in)
- 8x4, n=10000: device 182 us, host 41 us
- 64x16, n=10000: device 250 us, host 49 us
- 256x64, n=100000: device 692 us, host 297 us

## Conclusion
Per-call fixed costs (transfers and sync) dominate; the 1024-cell single-block reduction is about 25 us. The host path wins at every tested size. The device twin pays off only when the joint table is already resident on the device, so it should not be registered for KTC as a standalone per-call kernel. Next step if the device path is wanted: batch many joint tables into one launch (one grid row per table) so the fixed cost is amortised.

## Batched variant (mi_from_joint_batch, one block per table)
Correctness: max abs error vs host plug-in MI 1.5e-16 at T=32 and T=256 (64x16 and 8x4), n=10000.

Median wall per call:
- T=32, 64x16: batch 572 us, per-table device loop 7461 us, host loop 2601 us
- T=256, 64x16: batch 1457 us, per-table device loop 71794 us, host loop 16145 us
- T=256, 8x4: batch 582 us, per-table device loop 60073 us, host loop 6667 us

Conclusion: batching removes the fixed per-call cost (about 50x over the per-table loop), but the host loop is still faster
at every tested size. The batched kernel is correct and is kept as a non-default path; mi_from_joint has no KTC entry yet,
since the device never wins here. Re-measure if the joint tables already live on the device (no upload in the wall).
