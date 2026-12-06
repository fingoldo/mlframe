"""GPU twin of ``_fe_accuracy_gate_newton.fit_logistic_ridge_newton_numpy``: the binary L2 logistic fit by damped Newton, on the device.

One Newton iteration is five launches and no host branch: the accumulators are zeroed, the row kernel adds the penalised-loss gradient, the
lower triangle of the Hessian and the loss (``atomicAdd`` in double), one block solves the ``(p, p)`` system by Gaussian elimination with
partial pivoting and tests the stop rule, the row kernel evaluates the objective at the 12 backtracking steps ``1, 1/2, 1/4, ...`` in one
pass, and one thread takes the first step that decreases the objective. The host reads one 3-value state vector per iteration. The stop
test, the line search and the finiteness checks are the host's, so the weights match the host fit within solver tolerance.

Type-generic source: ``{REAL}`` is the input column type, one module per type; the Newton solve itself is always in double.

A design that fits the device in one row block stays resident for all iterations. A larger one is fed in row blocks of at most ``_BLOCK_BYTES``, uploaded again for every pass: the gradient, the
Hessian, the loss and the trial objectives are sums over the rows that every launch adds into the same accumulators, so the blocks of one pass simply add up and the solve and the step choice
(one block each) run once per iteration.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pyutilz.performance.gpu_hw_launch import block_size_for

from ._device_blocks import item_blocks
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the design (column-major, with its intercept column) and the labels
_MAX_ITER = 30
_GRAD_TOL = 1e-8
_LINE_SEARCH_STEPS = 12
#: the backtracking steps are evaluated in chunks of this many: the first chunk decides almost every iteration
_TRIAL_CHUNK = 4

_SRC = r"""
// dtype-ok: every buffer this kernel reads is created in this module as 64-bit (the Newton accumulators, weights, step and loss); only the design columns follow the module's real type, and they go to other kernels
extern "C" __global__ void nw_zero({ACC}* buf, const long long m)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i < m) buf[i] = 0.0;
}

__device__ __forceinline__ {ACC} warp_sum({ACC} v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// One row per thread. Each statistic entry is summed over the warp first (shuffles), then one atomicAdd per warp: the global atomics drop by
// the warp size. Every lane runs every entry (no early return), so the shuffles see the full mask.
extern "C" __global__ void newton_stats_{REAL}(
        const {REAL}* __restrict__ A, const {ACC}* __restrict__ y, const {ACC}* __restrict__ w,
        const long long n, const int p, {ACC}* __restrict__ grad, {ACC}* __restrict__ hess, {ACC}* __restrict__ loss)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const bool live = i < n;
    const int lane = threadIdx.x & 31;
    const {REAL}* row = live ? A + i : A;
    {ACC} z = 0.0, r = 0.0, s = 0.0, lse = 0.0, yi = 0.0;
    if (live) {
        for (int a = 0; a < p; ++a) z += ({ACC})row[(long long)a * n] * w[a];
        const {ACC} mu = 1.0 / (1.0 + exp(-z));
        yi = y[i];
        r = mu - yi;
        s = mu * (1.0 - mu);
        lse = (z > 0.0) ? z + log1p(exp(-z)) : log1p(exp(z));
    }
    const {ACC} lv = warp_sum(live ? lse - yi * z : 0.0);
    if (lane == 0) atomicAdd(loss, lv);
    for (int a = 0; a < p; ++a) {
        const {ACC} xa = live ? ({ACC})row[(long long)a * n] : 0.0;
        const {ACC} gv = warp_sum(xa * r);
        if (lane == 0) atomicAdd(&grad[a], gv);
        for (int b = 0; b <= a; ++b) {
            const {ACC} hv = warp_sum(live ? s * xa * ({ACC})row[(long long)b * n] : 0.0);
            if (lane == 0) atomicAdd(&hess[a * p + b], hv);
        }
    }
}

// Solve (H + reg) step = g_pen in one block, where g_pen = grad + reg * w and H is the symmetrised lower triangle; state[0]: 0 running,
// 1 converged, 2 failed; state[1]: the objective at w; state[2]: 1 when the step is finite. M is the augmented matrix, p rows of p + 1
// columns (the last one is the penalised gradient), in a scratch buffer of the card.
// dtype-ok: every buffer this kernel reads is created in this module as 64-bit (the Newton accumulators, weights, step and loss); only the design columns follow the module's real type, and they go to other kernels
extern "C" __global__ void nw_solve(const {ACC}* __restrict__ grad, const {ACC}* __restrict__ hess, const {ACC}* __restrict__ loss,
                                    const {ACC}* __restrict__ w, const {ACC} lam, const int p, const {ACC} tol,
                                    {ACC}* __restrict__ step, {ACC}* __restrict__ state, {ACC}* __restrict__ M)
{
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int W = p + 1;
    // the lower triangle, row-major: thread idx reads entry idx (consecutive threads read consecutive entries) and writes its mirror
    // coalescing-ok: hess[idx] is read at the thread's own flat index (unit stride across the block); the mirror is a shared-memory write
    for (int idx = tid; idx < p * p; idx += nt) {
        const int a = idx / p;
        const int b = idx - a * p;
        if (b <= a) {
            {ACC} h = hess[idx];
            if (a == b) h += ((a < p - 1) ? lam : 0.0) + 1e-12;
            M[a * W + b] = h;
            M[b * W + a] = h;
        }
    }
    for (int a = tid; a < p; a += nt) M[a * W + p] = grad[a] + ((a < p - 1) ? lam : 0.0) * w[a];
    __syncthreads();
    __shared__ int bad;
    __shared__ int done;
    if (tid == 0) {
        bad = 0;
        {ACC} gmax = 0.0, pen = 0.0;
        int wfin = 1;
        for (int a = 0; a < p; ++a) {
            if (!isfinite(w[a])) wfin = 0;
            gmax = fmax(gmax, fabs(M[a * W + p]));
            if (a < p - 1) pen += w[a] * w[a];
        }
        state[1] = loss[0] + 0.5 * lam * pen;
        state[2] = 1.0;
        done = 0;
        if (!wfin) { state[0] = 2.0; done = 1; }
        else if (gmax < tol) { state[0] = 1.0; done = 1; }
    }
    __syncthreads();
    if (done) return;
    for (int k = 0; k < p; ++k) {
        if (tid == 0) {
            int piv = k;
            for (int i = k + 1; i < p; ++i) if (fabs(M[i * W + k]) > fabs(M[piv * W + k])) piv = i;
            if (piv != k) for (int j = 0; j <= p; ++j) { const {ACC} t = M[k * W + j]; M[k * W + j] = M[piv * W + j]; M[piv * W + j] = t; }
            if (!(fabs(M[k * W + k]) > 1e-300)) bad = 1;
        }
        __syncthreads();
        if (bad) break;
        for (int i = k + 1 + tid; i < p; i += nt) {
            const {ACC} f = M[i * W + k] / M[k * W + k];
            for (int j = k; j <= p; ++j) M[i * W + j] -= f * M[k * W + j];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (bad) {
            state[2] = 0.0;
        } else {
            for (int i = p - 1; i >= 0; --i) {
                {ACC} s = M[i * W + p];
                for (int j = i + 1; j < p; ++j) s -= M[i * W + j] * step[j];
                step[i] = s / M[i * W + i];
            }
            for (int i = 0; i < p; ++i) if (!isfinite(step[i])) state[2] = 0.0;
        }
    }
}

// Objective at the backtracking steps t_k = 2^-k (k < K): one pass over the rows, the k sums in shared memory, one atomic per block and step.
// The objective at the K backtracking steps t_k = 2^-k (K <= NW_KMAX): z(t) = row . (w - t step) is linear in t, so the two dot products
// are taken once per row and each step is z0 - t dz. Each thread keeps its K sums in registers; a warp reduces each sum, a block reduces
// the warps through shared memory, and one atomicAdd per block and step lands in loss_t.
extern "C" __global__ void nw_trials_{REAL}(
        const {REAL}* __restrict__ A, const {ACC}* __restrict__ y, const {ACC}* __restrict__ w, const {ACC}* __restrict__ step,
        const long long n, const int p, const int K, const int k0, {ACC}* __restrict__ loss_t)
{
    __shared__ {ACC} part[32 * 16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    {ACC} acc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const {REAL}* row = A + i;
        {ACC} z0 = 0.0, dz = 0.0;
        for (int a = 0; a < p; ++a) {
            const {ACC} xa = ({ACC})row[(long long)a * n];
            z0 += xa * w[a];
            dz += xa * step[a];
        }
        const {ACC} yi = y[i];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k < K) {
                const {ACC} z = z0 - ldexp(1.0, -(k0 + k)) * dz;
                const {ACC} lse = (z > 0.0) ? z + log1p(exp(-z)) : log1p(exp(z));
                acc[k] += lse - yi * z;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (k < K) {
            const {ACC} v = warp_sum(acc[k]);
            if (lane == 0) part[warp * 16 + k] = v;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < K) {
        {ACC} s = 0.0;
        for (int q = 0; q < nw; ++q) s += part[q * 16 + lane];
        atomicAdd(&loss_t[k0 + lane], s);
    }
}

// The first backtracking step of the chunk [k0, k0 + K) whose objective does not exceed the objective at w; w moves to it and state[1] takes its
// objective. No step in the chunk: state[0] = 3 when steps remain (the host runs the next chunk), else 2 (failed).
// dtype-ok: every buffer this kernel reads is created in this module as 64-bit (the Newton accumulators, weights, step and loss); only the design columns follow the module's real type, and they go to other kernels
extern "C" __global__ void nw_select(const {ACC}* __restrict__ loss_t, const {ACC}* __restrict__ step, {ACC}* __restrict__ w,
                                     const {ACC} lam, const int p, const int K, const int k0, const int total, {ACC}* __restrict__ state)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (state[0] == 1.0 || state[0] == 2.0) return;
    if (state[2] == 0.0) { state[0] = 2.0; return; }
    const {ACC} f = state[1];
    for (int k = 0; k < K; ++k) {
        const int kk = k0 + k;
        const {ACC} t = ldexp(1.0, -kk);
        {ACC} pen = 0.0;
        for (int a = 0; a < p - 1; ++a) { const {ACC} v = w[a] - t * step[a]; pen += v * v; }
        const {ACC} fk = loss_t[kk] + 0.5 * lam * pen;
        if (fk <= f) {
            for (int a = 0; a < p; ++a) w[a] -= t * step[a];
            state[1] = fk;
            state[0] = 0.0;
            return;
        }
    }
    state[0] = (k0 + K < total) ? 3.0 : 2.0;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> dict:
    """The module's kernels for ``real`` (``"double"`` or ``"float"``), compiled once per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("{ACC}", "double"), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = {
                "zero": mod.get_function("nw_zero"),
                "stats": mod.get_function(f"newton_stats_{real}"),
                "solve": mod.get_function("nw_solve"),
                "trials": mod.get_function(f"nw_trials_{real}"),
                "select": mod.get_function("nw_select"),
            }
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def _fit_device(cp: Any, ks: dict, feed: Any, lam: float, n: int, p: int) -> "tuple[Any, float] | None":
    """The device Newton loop: the iteration is the five launches above, the host reads the state once per iteration. ``feed()`` yields the row blocks ``(A, y, rows)`` of one pass."""
    K = _LINE_SEARCH_STEPS
    # one accumulator buffer, zeroed each iteration: grad (p), hess (p * p), loss (1), the K trial objectives, the state (3)
    n_acc = p + p * p + 1 + K + 3
    acc = cp.zeros(n_acc, dtype=cp.float64)  # Intentional float64: the Newton statistics accumulate in double
    grad = acc[:p]
    hess = acc[p : p + p * p]
    loss = acc[p + p * p : p + p * p + 1]
    loss_t = acc[p + p * p + 1 : p + p * p + 1 + K]
    state = acc[n_acc - 3 :]
    w = cp.zeros(p, dtype=cp.float64)  # Intentional float64: the weights are solved in double precision
    # Intentional float64: the Newton step and the augmented solve are double precision, as the host solve
    step = cp.zeros(p, dtype=cp.float64)
    # Intentional float64: the augmented solve is double precision, as the host solve
    scratch = cp.empty(p * (p + 1), dtype=cp.float64)  # the augmented matrix of the solve
    tol = _GRAD_TOL * max(1.0, float(n)) ** 0.5
    t_stats = block_size_for(ks["stats"], work_items=n)
    t_solve = min(256, max(32, p))
    t_trials = block_size_for(ks["trials"], work_items=n)
    t_zero = threads_for(ks["zero"], n_acc)
    zero_blocks = (n_acc + t_zero - 1) // t_zero
    for _ in range(_MAX_ITER):
        _newton_iteration(ks, feed, w, step, acc, grad, hess, loss, loss_t, state, scratch, lam, n, p, tol, (zero_blocks, t_zero), t_stats, t_solve, t_trials)
        status = int(state.get()[0])  # one transfer per iteration
        k0 = _TRIAL_CHUNK
        while status == 3:  # no step of the first chunk decreased the objective: the next chunk of steps (rare)
            _trial_chunk(ks, feed, w, step, loss_t, state, lam, p, k0, t_trials)
            k0 += _TRIAL_CHUNK
            status = int(state.get()[0])
        if status == 1:
            return w[:-1].copy(), float(w[-1])
        if status == 2:
            return None
    return None


def _newton_iteration(ks, feed, w, step, acc, grad, hess, loss, loss_t, state, scratch, lam, n, p, tol, zero_blocks, t_stats, t_solve, t_trials) -> None:
    """One Newton iteration as five launches (the statistics and the trial objectives once per row block): zero the accumulators, the statistics at ``w``, the solve and the stop test, the objective at the
    K backtracking steps, the step choice (state[0] becomes 1 on convergence, 2 on failure)."""
    ks["zero"]((zero_blocks[0],), (zero_blocks[1],), (acc, np_int64(acc.shape[0])))
    for A, y, rows in feed():
        ks["stats"](((rows + t_stats - 1) // t_stats,), (t_stats,), (A, y, w, np_int64(rows), np_int32(p), grad, hess, loss))
    ks["solve"]((1,), (t_solve,), (grad, hess, loss, w, float(lam), np_int32(p), float(tol), step, state, scratch))
    _trial_chunk(ks, feed, w, step, loss_t, state, lam, p, 0, t_trials)


def _trial_chunk(ks, feed, w, step, loss_t, state, lam, p, k0, t_trials) -> None:
    """The objective at the backtracking steps ``k0 .. k0 + _TRIAL_CHUNK`` (summed over the row blocks) and the first accepted of them (see ``nw_select``)."""
    for A, y, rows in feed():
        ks["trials"]((min((rows + t_trials - 1) // t_trials, 1024),), (t_trials,), (A, y, w, step, np_int64(rows), np_int32(p), np_int32(_TRIAL_CHUNK), np_int32(k0), loss_t))
    ks["select"]((1,), (1,), (loss_t, step, w, float(lam), np_int32(p), np_int32(_TRIAL_CHUNK), np_int32(k0), np_int32(_LINE_SEARCH_STEPS), state))


def np_int64(v: int) -> Any:
    """A 64-bit kernel scalar (the launch arguments are typed)."""
    return np.int64(v)


def np_int32(v: int) -> Any:
    """A 32-bit kernel scalar (the launch arguments are typed)."""
    return np.int32(v)


def fit_logistic_ridge_newton_dev(X: Any, y01: Any, C: float = 1.0, real: str = "double") -> "tuple[Any, float] | None":
    """``(weights, intercept)`` of the L2 logistic fit with inverse strength ``C``, equal to ``fit_logistic_ridge_newton_numpy(X, y01, C)``.

    ``weights`` is a device array; ``None`` when Newton does not converge to a finite optimum, as on the host."""
    import cupy as cp

    ks = _kernels(cp, real)
    # Intentional float64: the design of the Newton solve is double; the float module reads the float32 columns
    dtype = cp.float64 if real == "double" else cp.float32
    n = int(X.shape[0])
    X2 = X.reshape(n, -1)
    p = int(X2.shape[1]) + 1
    labels = y01.ravel()
    blocks = item_blocks(cp, n, (p + 1) * np.dtype(dtype).itemsize + 8, _BLOCK_BYTES)

    def build(r0: int, r1: int) -> tuple:
        """The design of the rows ``r0:r1`` column-major (``p x rows``, the intercept column last: the row-per-thread kernels then read each column coalesced) and their labels."""
        Xb = cp.asarray(X2[r0:r1], dtype=dtype)
        A = cp.ascontiguousarray(cp.concatenate([Xb, cp.ones((r1 - r0, 1), dtype=dtype)], axis=1).T)
        # Intentional float64: the labels are double precision for the Newton statistics
        return A, cp.ascontiguousarray(cp.asarray(labels[r0:r1], dtype=cp.float64)), r1 - r0

    if len(blocks) == 1:
        resident = [build(0, n)]

        def feed() -> Any:
            """The one resident block."""
            return list(resident)

    else:

        def feed() -> Any:
            """The row blocks of one pass, uploaded as they are reached."""
            return (build(r0, r1) for r0, r1 in blocks)

    return _fit_device(cp, ks, feed, 1.0 / float(C), n, p)
