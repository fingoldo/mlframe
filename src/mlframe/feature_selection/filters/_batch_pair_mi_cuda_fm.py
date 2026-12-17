"""Pair-MI CuPy ``RawKernel`` over FEATURE-MAJOR byte codes: one block per pair, coalesced 4-byte loads, int32 shared histogram.

The row-major kernels (`batch_pair_mi_cuda`, `batch_pair_mi_cuda_shared_fused`) read `factors_data[i * n_features + a]`: the 32 lanes of a warp touch 32 different rows, 601 bytes apart at 600
columns, so every request fetches 32 sectors for 32 useful bytes. Measured on 179700 pairs of 100000 rows (GTX 1050 Ti): 105 microseconds per pair, 2.8 GB/s effective against ~112 GB/s of
the card. Here the codes are transposed once on the device to `(n_features, n_pad)` unsigned bytes (rows padded to a multiple of four so every column starts word-aligned), a thread reads four
consecutive rows of a column as one 32-bit word, and the histogram counts stay in a dynamic-shared int32 array exactly as in the shared-fused kernel. The finalising reduction is the
shared-fused kernel's, line for line, so the MI of a pair is the same double (`tests/feature_selection/gpu/test_batch_pair_mi_cuda_fm.py` checks equality with the row-major kernel).

Applies when every code and class fits a byte (`nbins <= 256`, `n_classes_y <= 256`); otherwise the caller keeps the row-major kernels. Counts are exact integers, so the result does not depend
on the order the threads add in. Its CPU twin is ``batch_pair_mi_njit_prange`` (an ``@njit`` host kernel).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from ._batch_pair_mi_cuda_shared_fused import shared_fused_kernel_fits_budget, validate_pair_codes
from ._column_gather_ktc import gather_columns_cm_auto as gather_columns_cm
from ._kernel_types import render

logger = logging.getLogger(__name__)

try:
    import cupy as _cp

    _CUPY_AVAIL = True
except ImportError:
    _cp = None
    _CUPY_AVAIL = False

_FM_KERNEL: Any = None
_LAUNCH_LOCK = threading.Lock()
_DRIVER_SHARED_MEM_HEADROOM_BYTES = 2048

_PAIR_MI_FM_SRC = render(r"""
extern "C" __global__
void pair_mi_feature_major(
    const unsigned char* __restrict__ cm,       // (n_features, n_pad) feature-major byte codes
    const unsigned char* __restrict__ ycodes,   // (n_pad,) byte class codes
    const long long* __restrict__ pair_a,
    const long long* __restrict__ pair_b,
    const int* __restrict__ nbins,
    const {ACC}* __restrict__ freqs_y,
    const long long n_samples, const long long n_pad, const int n_pairs,
    const int max_joint, const int n_classes_y, const {ACC} inv_n,
    {ACC}* __restrict__ mi_out
) {
    extern __shared__ int sh[];
    __shared__ {ACC} warp_sums[32];
    int n_joint_cells = max_joint * n_classes_y;
    int total_cells = n_joint_cells + max_joint;
    int tid = threadIdx.x, nt = blockDim.x;
    for (int i = tid; i < total_cells; i += nt) sh[i] = 0;
    __syncthreads();

    int p = blockIdx.x;
    if (p >= n_pairs) return;
    long long a = pair_a[p];
    long long b = pair_b[p];
    int nb_b = nbins[b];
    const unsigned int* wa = (const unsigned int*)(cm + a * n_pad);
    const unsigned int* wb = (const unsigned int*)(cm + b * n_pad);
    const unsigned int* wy = (const unsigned int*)ycodes;
    long long n_words = n_samples >> 2;
    for (long long w = tid; w < n_words; w += nt) {
        unsigned int xa = wa[w], xb = wb[w], xy = wy[w];
        #pragma unroll
        for (int s = 0; s < 32; s += 8) {
            int cls_x = (int)((xa >> s) & 255u) * nb_b + (int)((xb >> s) & 255u);
            int cls_y = (int)((xy >> s) & 255u);
            atomicAdd(&sh[cls_x * n_classes_y + cls_y], 1);
            atomicAdd(&sh[n_joint_cells + cls_x], 1);
        }
    }
    for (long long i = (n_words << 2) + tid; i < n_samples; i += nt) {
        int cls_x = (int)cm[a * n_pad + i] * nb_b + (int)cm[b * n_pad + i];
        int cls_y = (int)ycodes[i];
        atomicAdd(&sh[cls_x * n_classes_y + cls_y], 1);
        atomicAdd(&sh[n_joint_cells + cls_x], 1);
    }
    __syncthreads();

    {ACC} loc = 0.0;
    for (int idx = tid; idx < n_joint_cells; idx += nt) {
        int jc = sh[idx];
        if (jc == 0) continue;
        int i = idx / n_classes_y;
        int j = idx - i * n_classes_y;
        int fx = sh[n_joint_cells + i];
        if (fx == 0) continue;
        {ACC} prob_y = freqs_y[j];
        if (prob_y <= 0.0) continue;
        {ACC} prob_x = ({ACC})fx * inv_n;
        {ACC} jf = ({ACC})jc * inv_n;
        loc += jf * log(jf / (prob_x * prob_y));
    }
    for (int off = 16; off > 0; off >>= 1) loc += __shfl_down_sync(0xffffffffu, loc, off);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = loc;
    __syncthreads();
    if (tid == 0) {
        {ACC} total = 0.0;
        for (int w = 0; w < (nt >> 5); ++w) total += warp_sums[w];
        mi_out[p] = total;
    }
}
""")


# Version 2 (``_PAIR_MI_FM_V2_SRC``): the same counts and the same finalising arithmetic, so the MI of a pair is the same double. Version 1 added two shared atomics a row: the joint (x, y) cell
# and the x marginal; the marginal of cell x is the sum of its ``n_classes_y`` joint cells, so here the finalising loop forms it from the table (``n_classes_y`` shared reads per non-empty
# cell) and a row costs one atomic. The row index ``(a * nb_b + b) * ny + y`` of two rows rides the 16-bit halves of one word (``__byte_perm`` pulls bytes 0 and 2 or 1 and 3), and the
# columns are read sixteen rows a load when the row pitch is a multiple of 16 (the launcher pads to 16). ``NY`` compiles the class count in (2 for a binary target).
# Measured on the GTX 1050 Ti (launcher walls, interleaved, 51 to 65 C at 1721 to 1746 MHz): the fit's call, 507528 pairs of 1008 columns at 100000 rows, 18 bins, binary target: 1740.9 ms
# against 1182.3 ms (median of 3); 2016 pairs of 64 columns, 3 classes: 15.1 against 12.8 ms; bit-identical MI. nvprof at 8128 pairs: occupancy 0.97 for both, DRAM read 31.8 against 50.0 GB/s,
# stall_exec_dependency 41.9 against 49.6 percent: the shared atomics (random cells, bank conflicts within a warp) bound the kernel now, not the loads.
_PAIR_MI_FM_V2_SRC = render(r"""
#ifndef NY
#define NY 0
#endif
#define FM_ROW4(A, B, Y) {                                                                                     \
        const unsigned ae = __byte_perm(A, 0u, 0x4240), ao = __byte_perm(A, 0u, 0x4341);                     \
        const unsigned be = __byte_perm(B, 0u, 0x4240), bo = __byte_perm(B, 0u, 0x4341);                     \
        const unsigned ye = __byte_perm(Y, 0u, 0x4240), yo = __byte_perm(Y, 0u, 0x4341);                     \
        const unsigned oe = ae * ma4 + be * ny4 + (ye << 2), oo = ao * ma4 + bo * ny4 + (yo << 2);           \
        atomicAdd((int*)(hb + (oe & 0xffffu)), 1); atomicAdd((int*)(hb + (oe >> 16)), 1);                    \
        atomicAdd((int*)(hb + (oo & 0xffffu)), 1); atomicAdd((int*)(hb + (oo >> 16)), 1); }

extern "C" __global__
void pair_mi_feature_major_v2(
    const unsigned char* __restrict__ cm, const unsigned char* __restrict__ ycodes, const long long* __restrict__ pair_a, const long long* __restrict__ pair_b,
    const int* __restrict__ nbins, const {ACC}* __restrict__ freqs_y, const long long n_samples, const long long n_pad, const int n_pairs,
    const int max_joint, const int n_classes_y, const {ACC} inv_n, {ACC}* __restrict__ mi_out
) {
    extern __shared__ int sh[];
    __shared__ {ACC} warp_sums[32];
    const int ny = NY > 0 ? NY : n_classes_y;
    const int n_joint_cells = max_joint * ny;
    const int tid = threadIdx.x, nt = blockDim.x;
    for (int i = tid; i < n_joint_cells; i += nt) sh[i] = 0;
    __syncthreads();
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const long long a = pair_a[p], b = pair_b[p];
    const int nb_b = nbins[b];
    // byte steps of one a code and one b code: the table fits the shared memory, so both stay below 2^16 and the two 16-bit halves of a word never carry into each other
    const unsigned ma4 = (unsigned)(nb_b * ny) << 2, ny4 = (unsigned)ny << 2;
    char* hb = (char*)sh;
    const unsigned char* ca = cm + a * n_pad;
    const unsigned char* cb = cm + b * n_pad;
    const int n = (int)n_samples;
    int w0 = 0;
    if ((n_pad & 15) == 0) {
        const int n16 = n >> 4;
        const uint4* a16 = (const uint4*)ca;
        const uint4* b16 = (const uint4*)cb;
        const uint4* y16 = (const uint4*)ycodes;
        for (int g = tid; g < n16; g += nt) {
            const uint4 va = a16[g], vb = b16[g], vy = y16[g];
            FM_ROW4(va.x, vb.x, vy.x)
            FM_ROW4(va.y, vb.y, vy.y)
            FM_ROW4(va.z, vb.z, vy.z)
            FM_ROW4(va.w, vb.w, vy.w)
        }
        w0 = n16 << 2;
    }
    const int n4 = n >> 2;
    for (int g = w0 + tid; g < n4; g += nt) {
        const unsigned xa = ((const unsigned*)ca)[g], xb = ((const unsigned*)cb)[g], xy = ((const unsigned*)ycodes)[g];
        FM_ROW4(xa, xb, xy)
    }
    for (int i = (n4 << 2) + tid; i < n; i += nt) atomicAdd(&sh[((int)ca[i] * nb_b + (int)cb[i]) * ny + (int)ycodes[i]], 1);
    __syncthreads();
    {ACC} loc = 0.0;
    for (int idx = tid; idx < n_joint_cells; idx += nt) {
        const int jc = sh[idx];
        if (jc == 0) continue;
        const int i = idx / ny;
        const int j = idx - i * ny;
        int fx = 0;
        for (int t = 0; t < ny; ++t) fx += sh[i * ny + t];
        const {ACC} prob_y = freqs_y[j];
        if (prob_y <= 0.0) continue;
        const {ACC} prob_x = ({ACC})fx * inv_n;
        const {ACC} jf = ({ACC})jc * inv_n;
        loc += jf * log(jf / (prob_x * prob_y));
    }
    for (int off = 16; off > 0; off >>= 1) loc += __shfl_down_sync(0xffffffffu, loc, off);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = loc;
    __syncthreads();
    if (tid == 0) {
        {ACC} total = 0.0;
        for (int w = 0; w < (nt >> 5); ++w) total += warp_sums[w];
        mi_out[p] = total;
    }
}
""")


def codes_fit_bytes(factors_data: np.ndarray, classes_y: np.ndarray, nbins: np.ndarray, freqs_y: np.ndarray) -> bool:
    """Whether every code, class and cardinality fits the byte layout (the kernel's applicability test)."""
    if int(freqs_y.shape[0]) > 256 or (nbins.size and int(np.max(nbins)) > 256):
        return False
    if factors_data.size and (int(factors_data.min()) < 0 or int(factors_data.max()) > 255):
        return False
    return not classes_y.size or (int(classes_y.min()) >= 0 and int(classes_y.max()) <= 255)


#: Bytes of the column-major block the host gathers for one launch of a streamed call (the block is on the host and on the card at once; 1141 columns of 1000000 rows are 1.1 GB).
_HOST_BLOCK_BYTES = 512 * 1024 * 1024


def _get_kernel() -> Any:
    """Lazy-compile and cache the RawKernel."""
    global _FM_KERNEL
    if _FM_KERNEL is None:
        _FM_KERNEL = _cp.RawKernel(_PAIR_MI_FM_SRC, "pair_mi_feature_major")
    return _FM_KERNEL


_FM_V2_KERNELS: dict = {}


def fm_v2_enabled() -> bool:
    """Version 2 of the kernel, on unless ``MLFRAME_PAIR_FM_V2=0``."""
    import os

    return os.environ.get("MLFRAME_PAIR_FM_V2", "1").strip() != "0"


def _get_kernel_v2(n_classes_y: int) -> Any:
    """The version-2 kernel, with the class count compiled in for a binary target (``NY`` 2) and read at run time otherwise; built once per process and form."""
    ny = 2 if int(n_classes_y) == 2 else 0
    with _LAUNCH_LOCK:
        kern = _FM_V2_KERNELS.get(ny)
        if kern is None:
            kern = _FM_V2_KERNELS[ny] = _cp.RawKernel("#define NY %d\n" % ny + _PAIR_MI_FM_V2_SRC, "pair_mi_feature_major_v2")
        return kern


def batch_pair_mi_cuda_feature_major(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    threads_per_block: int = 256,
) -> np.ndarray:
    """MI per pair (nats) from byte codes in feature-major layout; raises when the shape does not fit the kernel (byte codes, shared-memory budget), so the caller falls back to the row-major kernels."""
    if not _CUPY_AVAIL:
        raise RuntimeError("cupy is not available on this host")
    n_pairs = int(pair_a.shape[0])
    if n_pairs == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: MI statistic output compared at full precision
    n_samples = int(factors_data.shape[0])
    if n_samples == 0:
        return np.zeros(n_pairs, dtype=np.float64)  # Intentional float64: MI statistic output compared at full precision
    n_classes_y = int(freqs_y.shape[0])
    nbins_i = np.ascontiguousarray(nbins, dtype=np.int32)
    pa = np.ascontiguousarray(pair_a, dtype=np.int64)
    pb = np.ascontiguousarray(pair_b, dtype=np.int64)
    joint = nbins_i[pa].astype(np.int64) * nbins_i[pb].astype(np.int64)
    if np.any(joint < 1):
        raise ValueError("degenerate pair: joint cardinality < 1")
    max_joint = int(joint.max())
    if not codes_fit_bytes(factors_data, classes_y, nbins_i, freqs_y):
        raise ValueError("codes do not fit the byte layout")
    validate_pair_codes(factors_data, pa, pb, nbins_i, classes_y, n_classes_y)
    shared_bytes = shared_fused_kernel_fits_budget(max_joint, n_classes_y)
    if shared_bytes == 0:
        raise RuntimeError("batch_pair_mi_cuda_feature_major: histogram exceeds the shared-memory budget")

    # Streaming in column blocks: the byte matrix goes up whole (and is transposed on the device) when the VRAM cushion admits the columns the pairs reference twice over (the row-major upload and the
    # feature-major copy); otherwise the pairs go in chunks that touch a bounded set of columns and only each chunk's columns are gathered on the host and uploaded.
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion
    from ._pair_operand_blocks import operand_block_limit, pair_chunks_by_operand_block

    n_pad = (n_samples + 3) & ~3
    n_used = int(np.unique(np.concatenate([pa, pb])).shape[0])
    if fe_gpu_has_vram_cushion(n_used * (n_samples + n_pad)):
        return _launch_pairs(factors_data, pa, pb, nbins_i, classes_y, freqs_y, max_joint, shared_bytes, threads_per_block, gather_on_host=False)
    limit = operand_block_limit(n_used, n_pad, 16)  # a block lives on the card as its column-major copy only: the host gathers and transposes it
    if not limit:
        raise RuntimeError("batch_pair_mi_cuda_feature_major: not even two operand columns fit the VRAM cushion")
    limit = min(limit, max(2, _HOST_BLOCK_BYTES // max(1, n_pad)))  # the host holds the block while it is uploaded: a bounded share of the machine's memory
    out = np.empty(n_pairs, dtype=np.float64)  # Intentional float64: MI statistic output compared at full precision
    pair_blocks = pair_chunks_by_operand_block(pa, pb, limit)
    for chunk in pair_blocks:
        out[chunk] = _launch_pairs(
            factors_data, pa[chunk], pb[chunk], nbins_i, classes_y, freqs_y, max_joint, shared_bytes, threads_per_block, gather_on_host=True
        )
    return out


def _launch_pairs(
    factors_data: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    nbins_i: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    max_joint: int,
    shared_bytes: int,
    threads_per_block: int,
    gather_on_host: bool,
) -> np.ndarray:
    """Upload the byte codes (all columns, or with ``gather_on_host`` only the columns the pairs reference, indices remapped) feature-major and run the kernel once: the MI vector of the pairs."""
    n_samples = int(factors_data.shape[0])
    n_pairs = int(pa.shape[0])
    n_classes_y = int(freqs_y.shape[0])
    v2 = fm_v2_enabled()
    pad = 16 if v2 else 4  # version 2 reads sixteen rows a load from a 16-byte aligned column
    n_pad = (n_samples + pad - 1) & ~(pad - 1)
    if gather_on_host:
        # the columns of the chunk are gathered and transposed on the host on every core, already padded to whole words: one upload, no device transpose
        used, inverse = np.unique(np.concatenate([pa, pb]), return_inverse=True)
        d_cm = _cp.asarray(gather_columns_cm(factors_data, used, pad_to=pad))
        nbins_i = np.ascontiguousarray(nbins_i[used])
        pa, pb = inverse[:n_pairs].astype(np.int64), inverse[n_pairs:].astype(np.int64)
    else:
        # transpose on the device: upload the row-major bytes once, then one (features, rows) copy with the rows padded to whole words
        if factors_data.dtype == np.int8 and factors_data.flags.c_contiguous:
            from ._fe_resident_operands import resident_if_room

            d_rm = resident_if_room(factors_data, "pair_codes").view(_cp.uint8)  # the same bits as the uint8 cast; the pair-admission pass reads the same resident matrix
        else:
            d_rm = _cp.asarray(np.ascontiguousarray(factors_data, dtype=np.uint8))
        d_cm = _cp.zeros((int(factors_data.shape[1]), n_pad), dtype=_cp.uint8)
        d_cm[:, :n_samples] = d_rm.T
        del d_rm
    d_y = _cp.zeros(n_pad, dtype=_cp.uint8)
    d_y[:n_samples] = _cp.asarray(np.ascontiguousarray(classes_y, dtype=np.uint8))
    d_pa, d_pb = _cp.asarray(pa), _cp.asarray(pb)
    d_nbins = _cp.asarray(nbins_i)
    d_freqs = _cp.asarray(np.ascontiguousarray(freqs_y, dtype=np.float64))  # Intentional float64: the kernel signature declares double
    d_out = _cp.zeros(n_pairs, dtype=_cp.float64)  # Intentional float64: the kernel signature declares double
    kernel = _get_kernel_v2(n_classes_y) if v2 else _get_kernel()
    if v2:
        shared_bytes = int(max_joint) * n_classes_y * 4  # no marginal row
    static_budget = 49152 - _DRIVER_SHARED_MEM_HEADROOM_BYTES
    with _LAUNCH_LOCK:
        if shared_bytes > static_budget:
            kernel.max_dynamic_shared_size_bytes = shared_bytes
        kernel(
            (n_pairs,),
            (int(threads_per_block),),
            (
                d_cm,
                d_y,
                d_pa,
                d_pb,
                d_nbins,
                d_freqs,
                np.int64(n_samples),
                np.int64(n_pad),
                np.int32(n_pairs),
                np.int32(max_joint),
                np.int32(n_classes_y),
                np.float64(1.0 / float(n_samples)),  # Intentional float64: scalar argument of a double-typed kernel parameter or accumulator
                d_out,
            ),  # Intentional float64: kernel ABI declares double inv_n
            shared_mem=shared_bytes,
        )
    return np.asarray(_cp.asnumpy(d_out))


__all__ = ["batch_pair_mi_cuda_feature_major", "codes_fit_bytes"]
