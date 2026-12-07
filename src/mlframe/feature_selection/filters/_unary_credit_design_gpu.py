"""The null design of one partner of the interaction credit on the device.

``_PartnerDesign`` (``_unary_credit_interaction``) builds, for one partner, the orthonormal basis ``q0`` of the intercept, the other columns, the partner's basis and the identity block of the column, the residual of
``y`` off it, and one orthonormal block per candidate form (the form's block ``[f(x), f(x) * b_1, ..., f(x) * b_K]`` projected off ``q0``). On the host that is about a hundred small numpy calls per form, 50 ms of a
design at 28 forms and 5000 rows; the arithmetic itself is a fifth of a gigaflop. The device builds all the forms' blocks at once (one elementwise product, one projection, one batched Gram) and the host decomposes the
tiny Gram matrices.

The device builds in the project's critical dtype (``_crit_np_dtype``: float32 by default). A block is projected off ``q0`` and then scaled to unit length, so a form nearly collinear with the identity
block (a wide ``tanh`` is nearly linear) leaves a direction that is rounding noise in float32; a float32 Gram resolves singular values down to about 1e-3 of the largest, so the rank tolerances are looser there. The
credit's null is built from the same blocks (the signs of the residual are flipped and projected on them), so a noise direction enters the observed share and its null alike: it costs a little power, not calibration.
Measured on 12 designs of 28 forms: the shares agree with the double precision host to 1e-4 of the largest, no rank differs, the leading form is the same.

The device answers when the kernel-tuning entry ``credit_design_backend`` (work = rows x forms) says so, else from the ``DEVICE_FALLBACK_ROWS`` floor; a card without room for the working set, or any device error,
leaves the host path to answer. ``MLFRAME_CREDIT_DESIGN_DEVICE=0|1`` forces a side.
"""

from __future__ import annotations

import collections
import logging
import threading
from typing import Any

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback

logger = logging.getLogger(__name__)

__all__ = ["design_arrays_dispatch", "design_arrays_host", "design_arrays_device", "design_device_chosen"]

#: rows x forms from which the device runs before a sweep has run: measured (double precision, GTX 1050 Ti), one design takes 42 ms on the host and 24 ms on the device at 2000 rows x 28 forms, 30 and 20 ms at 5000 x 6,
#: 125 and 56 ms at 5000 x 28, 489 and 174 ms at 20000 x 28; the scores of the blocks agree to 1e-14.
DEVICE_FALLBACK_ROWS = 20_000
_SWEEP_ROWS_OF_DESIGN = 5_000
_SWEEP_ROWS = [_SWEEP_ROWS_OF_DESIGN * k for k in (4, 8, 16, 28)]
_SALT = 1
#: share of the device room the working set may take.
_ROOM_SHARE = 0.3
_RANK_TOLS = (1e-7, 1e-6)
#: the rank tolerances of the float32 build: a float32 Gram resolves singular values only down to about 1e-3 of the largest, below that a direction is rounding noise.
_RANK_TOLS_F32 = (3e-4, 1e-3)


def design_arrays_host(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]") -> "tuple[np.ndarray, np.ndarray, list[np.ndarray]]":
    """Float64 reference: ``(q0, residual, blocks)`` of one partner, the code that ``_PartnerDesign`` carried."""
    from ._unary_credit_interaction import _block, _orthonormal_design
    from ._unary_credit_stats import apply_form, orthonormal_block

    n = x.shape[0]
    q0 = _orthonormal_design([*mains, *basis.T, *_block(x, basis).T], n)
    residual = y - q0 @ (q0.T @ y)
    width = 1 + basis.shape[1]
    stacked = np.concatenate([_block(apply_form(form, x), basis) for form in forms], axis=1)  # every form's block side by side: one projection off q0 for all of them
    stacked = stacked - stacked.mean(axis=0)
    stacked = stacked - q0 @ (q0.T @ stacked)
    return q0, residual, [orthonormal_block(stacked[:, i * width : (i + 1) * width]) for i in range(len(forms))]


def _orthonormal_columns(cp: Any, block: Any, tols: "tuple[float, float]" = _RANK_TOLS) -> Any:
    """``orthonormal_block`` of one ``(n, k)`` device matrix: unit-length columns, the Gram decomposed on the host in double precision (twice), the directions under the rank tolerance dropped."""
    lengths = cp.sqrt((block * block).sum(axis=0))
    keep = cp.asnumpy(lengths) > 0.0
    q = block[:, cp.asarray(keep)] / lengths[cp.asarray(keep)]
    for tol in tols:
        if q.shape[1] == 0:
            break
        # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
        w, v = np.linalg.eigh(cp.asnumpy(q.T @ q).astype(np.float64))
        kept = w > (tol * tol) * float(w[-1])
        q = q @ cp.asarray(v[:, kept] / np.sqrt(w[kept]), dtype=q.dtype)
    return q


def _orthonormal_blocks(cp: Any, blocks: Any, tols: "tuple[float, float]" = _RANK_TOLS) -> "list[np.ndarray]":
    """``orthonormal_block`` of every ``(n, w)`` slice of the ``(forms, n, w)`` device array at once: the Grams of all forms in one batched product, decomposed on the host, the transforms padded to ``w``
    columns (the kept directions first, zeros after) so that the second pass is a batched product too; the rank of each form is the number of kept directions of the last pass."""
    forms, _n, width = blocks.shape
    lengths = cp.sqrt((blocks * blocks).sum(axis=1))  # (forms, width)
    safe = cp.where(lengths > 0.0, lengths, 1.0)
    q = blocks / safe[:, None, :]  # a zero column stays zero: its eigenvalue is 0 and the rank test drops it
    ranks = np.zeros(forms, dtype=np.int64)
    for tol in tols:
        # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
        gram = cp.asnumpy(cp.matmul(q.transpose(0, 2, 1), q)).astype(np.float64)
        w, v = np.linalg.eigh(gram)  # ascending eigenvalues per form
        transform = np.zeros((forms, width, width))
        for f in range(forms):
            top = float(w[f, -1])
            kept = w[f] > (tol * tol) * top if top > 0.0 else np.zeros(width, dtype=bool)
            r = int(kept.sum())
            ranks[f] = r
            transform[f, :, :r] = v[f][:, kept] / np.sqrt(w[f][kept])
        q = cp.matmul(q, cp.asarray(transform, dtype=q.dtype))
    # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
    host = cp.asnumpy(q).astype(np.float64)
    return [np.ascontiguousarray(host[f, :, : int(ranks[f])]) for f in range(forms)]


_DESIGN_MEMO: "collections.OrderedDict" = collections.OrderedDict()  # (content key) -> (q0, blocks): the target-free part of a partner design
_DESIGN_MEMO_LOCK = threading.RLock()
_DESIGN_MEMO_MAX = 8


def _design_key(x: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]", single: bool) -> tuple:
    """Content key of the target-free part of a partner design: the column, the main columns, the partner basis, the forms and the precision."""
    from mlframe.utils.disk_cache import hash_array_content

    # Intentional float64: the content key of the design matrix, built in the same double as the design it keys
    mains_key = hash_array_content(np.ascontiguousarray(np.column_stack([np.asarray(m, dtype=np.float64) for m in mains]))) if mains else 0
    return (hash_array_content(np.ascontiguousarray(x)), tuple(x.shape), mains_key, hash_array_content(np.ascontiguousarray(basis)), tuple(str(getattr(f, "name", f)) for f in forms), bool(single))


def design_arrays_device(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]") -> "tuple[np.ndarray, np.ndarray, list[np.ndarray]]":
    """The device version of :func:`design_arrays_host`: ``(q0, residual, blocks)`` as double precision host arrays; the form values are taken on the host (``apply_form`` is per form code) and uploaded once.

    The products and projections run in the project's critical dtype (``_crit_np_dtype``: float32 by default, double precision with ``MLFRAME_CRIT_DTYPE_RELAXED=0``); a float32 Gram resolves singular values only down to about
    1e-3 of the largest, so the rank tolerances of that case are ``_RANK_TOLS_F32``. The Gram matrices are decomposed on the host in double precision either way."""
    import cupy as cp

    from ._unary_credit_stats import apply_form

    single = np.dtype(_crit_np_dtype()) == np.dtype(np.float32)
    # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
    dt = cp.float32 if single else cp.float64
    tols = _RANK_TOLS_F32 if single else _RANK_TOLS
    n = x.shape[0]
    yd = cp.asarray(y, dtype=dt)
    key = _design_key(x, mains, basis, forms, single)
    # one lock (re-entrant) across the lookup, the compute and the store: a second thread must not interleave between the test and the write
    with _DESIGN_MEMO_LOCK:
        hit = _DESIGN_MEMO.get(key)
        if hit is not None:
            _DESIGN_MEMO.move_to_end(key)
            # the partner design does not depend on the target: the dry runs of the target-link choice (the original and the linked target) and the passes of one fit share it, so only the residual is redone
            q0_host, blocks = hit
            q0 = cp.asarray(q0_host, dtype=dt)
            residual = yd - q0 @ (q0.T @ yd)
            # Intentional float64: the host residual is double, as the rank decisions above
            return q0_host, cp.asnumpy(residual).astype(np.float64), [b.copy() for b in blocks]
        xd = cp.asarray(x, dtype=dt)
        bd = cp.asarray(basis, dtype=dt)
        extended = cp.concatenate([cp.ones((n, 1), dtype=dt), bd], axis=1)  # (n, w): the column and its products with the partner's basis share this factor
        parts = [cp.ones((n, 1), dtype=dt)]
        if mains:
            # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
            parts.append(cp.asarray(np.column_stack([np.asarray(m, dtype=np.float64) for m in mains]), dtype=dt))
        parts += [bd, xd[:, None] * extended]
        q0 = _orthonormal_columns(cp, cp.concatenate(parts, axis=1), tols)
        residual = yd - q0 @ (q0.T @ yd)
        fx = cp.asarray(np.column_stack([apply_form(form, x) for form in forms]), dtype=dt)  # (n, forms)
        width = extended.shape[1]
        stacked = (fx[:, :, None] * extended[:, None, :]).reshape(n, len(forms) * width)
        stacked = stacked - stacked.mean(axis=0)
        stacked = stacked - q0 @ (q0.T @ stacked)
        blocks = _orthonormal_blocks(cp, cp.ascontiguousarray(stacked.reshape(n, len(forms), width).transpose(1, 0, 2)), tols)
        # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
        q0_host = cp.asnumpy(q0).astype(np.float64)
        _DESIGN_MEMO[key] = (q0_host, [b.copy() for b in blocks])
        while len(_DESIGN_MEMO) > _DESIGN_MEMO_MAX:
            _DESIGN_MEMO.popitem(last=False)  # evict-ok: memo of a deterministic design; a miss recomputes the same arrays
    # Intentional float64: the host residual is double, as the rank decisions above
    return q0_host, cp.asnumpy(residual).astype(np.float64), blocks


def _fits_device(n: int, n_forms: int, width: int) -> bool:
    """Whether the working set (the stacked blocks and a few copies of them, in double precision) fits ``_ROOM_SHARE`` of the room under this stage's pool limit."""
    import cupy as cp

    from ._device_sort_safe import device_room

    return bool(8 * 5 * n * n_forms * width <= _ROOM_SHARE * device_room(cp))


def design_arrays_dispatch(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]") -> "tuple[np.ndarray, np.ndarray, list[np.ndarray]]":
    """``(q0, residual, blocks)`` of a partner: on the device when the tuning entry (or the floor) chooses it and the working set fits, else on the host; a device failure falls back to the host."""
    n, n_forms = int(x.shape[0]), len(forms)
    if n_forms and design_device_chosen(n * n_forms):
        try:
            if _fits_device(n, n_forms, 1 + int(basis.shape[1])):
                return design_arrays_device(x, y, mains, basis, forms)
        except Exception as exc:
            from mlframe.utils.log_throttle import log_throttle

            log_throttle(logger, "credit_design_device_failed", logging.WARNING, "credit partner design: the device path failed (%s: %s); the host answers", type(exc).__name__, exc)
    return design_arrays_host(x, y, mains, basis, forms)


def _sweep_inputs(dims: dict) -> tuple:
    """A column of ``_SWEEP_ROWS_OF_DESIGN`` rows, 4 other columns, a 10-function partner basis and ``dims["n_samples"] // rows`` candidate forms."""
    from ._unary_credit_stats import candidate_forms

    n = _SWEEP_ROWS_OF_DESIGN
    k = max(1, int(dims["n_samples"]) // n)
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 3.0, n)
    mains = [rng.uniform(0.5, 3.0, n) for _ in range(4)]
    basis = np.column_stack([np.sin((j + 1) * mains[0]) for j in range(10)])
    y = x * mains[0] + 0.3 * rng.standard_normal(n)
    forms = (candidate_forms(x) * ((k // 28) + 1))[:k]
    return x, y, mains, basis, forms


def _scores_of(arrays: tuple) -> np.ndarray:
    """The share of the residual each form's block explains: the same for any orthonormal basis of the same span, so the host and the device compare through it."""
    _q0, residual, blocks = arrays
    norm = max(float(residual @ residual), 1e-300)
    return np.array([float(((q.T @ residual) ** 2).sum()) / norm for q in blocks])


def _sweep_host(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]") -> np.ndarray:
    """The host reference on the sweep inputs, as the per-form scores."""
    return _scores_of(design_arrays_host(x, y, mains, basis, forms))


def _sweep_device(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]") -> np.ndarray:
    """The device path on the sweep inputs, as the per-form scores."""
    return _scores_of(design_arrays_device(x, y, mains, basis, forms))


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="credit_design_backend",
        variant_fns=(design_arrays_host, design_arrays_device),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=2e-3, atol=1e-5, residency=False),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="credit_design_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for credit_design_backend failed: %s", e)
    _SPEC = None

design_device_chosen = ktc_device_chooser(__name__, "credit_design_backend", env="MLFRAME_CREDIT_DESIGN_DEVICE")
