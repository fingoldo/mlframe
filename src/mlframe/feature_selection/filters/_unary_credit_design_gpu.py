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
from ._device_budget import with_margin

from ._fe_usability_signal import _crit_np_dtype
from ._gpu_strict_fe._audit import audit_tag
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
    """``orthonormal_block`` of one ``(n, k)`` device matrix: unit-length columns, the Gram decomposed on the device in double precision (twice), the directions under the rank tolerance dropped.

    A zero column stays zero (its Gram eigenvalue is 0 and the rank test drops it), so no boolean selection of the non-zero columns is made: that selection read the lengths back and uploaded the mask twice
    (three transfers a call, 160 calls in a 10000 x 5 fit). One read of the eigenvalues a pass decides the rank."""
    lengths = cp.sqrt((block * block).sum(axis=0))
    q = block / cp.where(lengths > 0.0, lengths, 1.0)
    # the two passes of the rank test (``_RANK_TOLS``, one loose and one tight): a fixed pair, each pass a decomposition of the current Gram
    if q.shape[1]:
        q = _rank_pass(cp, q, tols[0])
    if q.shape[1]:
        q = _rank_pass(cp, q, tols[1])
    return q


def _rank_pass(cp: Any, q: Any, tol: float) -> Any:
    """One Gram decomposition of the unit-length columns ``q`` (device, double precision) and the rank test at ``tol``: the directions under it are
    scaled to zero, the others to unit length in the Gram's own metric."""
    # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double precision, on the device; only the eigenvalues are read
    w_d, v_d = cp.linalg.eigh((q.T @ q).astype(cp.float64))
    # the directions under the tolerance get a zero coefficient instead of being cut off: the width stays fixed, so no eigenvalue is read back
    # to the host (a zero column adds nothing to a projection, and its share is zero as for a dropped direction)
    keep = w_d > (tol * tol) * w_d[-1]
    scale = cp.where(keep, 1.0 / cp.sqrt(cp.maximum(w_d, 1e-300)), 0.0)
    return q @ (v_d * scale[None, :]).astype(q.dtype)


def _orthonormal_blocks(cp: Any, blocks: Any, tols: "tuple[float, float]" = _RANK_TOLS) -> "list[np.ndarray]":
    """``orthonormal_block`` of every ``(n, w)`` slice of the ``(forms, n, w)`` device array at once: the Grams of all forms in one batched product, decomposed on the host, the transforms padded to ``w``
    columns (the kept directions first, zeros after) so that the second pass is a batched product too; the rank of each form is the number of kept directions of the last pass.
    """
    forms, _n, width = blocks.shape
    lengths = cp.sqrt((blocks * blocks).sum(axis=1))  # (forms, width)
    safe = cp.where(lengths > 0.0, lengths, 1.0)
    q = blocks / safe[:, None, :]  # a zero column stays zero: its eigenvalue is 0 and the rank test drops it
    ranks_d = cp.zeros(forms, dtype=cp.int64)
    columns = cp.arange(width)[None, :]
    for tol in tols:
        # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double precision, on the device
        gram = cp.matmul(q.transpose(0, 2, 1), q).astype(cp.float64)
        w_d, v_d = cp.linalg.eigh(gram)  # ascending eigenvalues per form
        # the rank of each form from its eigenvalues (a suffix of the ascending ones, as the host's boolean selection takes them); the kept directions are the LAST r columns of the scaled eigenvectors and the
        # others are zeroed in place, so no gather moves them to the front (a zero column has a zero Gram eigenvalue and drops out of the next pass); the ranks are read once after the last pass
        top = w_d[:, -1]
        ranks_d = cp.where(top > 0.0, (w_d > ((tol * tol) * top)[:, None]).sum(axis=1), 0)
        keep = columns >= (width - ranks_d)[:, None]  # (forms, width): the last r columns hold a direction
        q = cp.matmul(q, cp.where(keep[:, None, :], v_d / cp.sqrt(w_d)[:, None, :], 0.0).astype(q.dtype))
    with audit_tag("credit_rank_eigenvalues"):  # the (forms,) ranks the slices below need on the host
        ranks = cp.asnumpy(ranks_d)
    # the blocks stay on the device: the observed and the null scores are products with them there, and a host reader takes a copy through ``host_blocks`` only if it runs
    return [cp.ascontiguousarray(q[f, :, width - int(ranks[f]) :]) for f in range(forms)]


def host_array(a: Any) -> np.ndarray:
    """``a`` as a double precision host array (a device array is copied back once)."""
    if hasattr(a, "__cuda_array_interface__"):
        import cupy as cp

        a = cp.asnumpy(a)
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64))  # Intentional float64: the host sums of squares of the credit test


def host_blocks(blocks: "list[Any]") -> "list[np.ndarray]":
    """The blocks of a design as double precision host arrays (a device-built design keeps them on the card; the host consumers copy them once)."""
    out = []
    for b in blocks:
        if hasattr(b, "__cuda_array_interface__"):
            import cupy as cp

            b = cp.asnumpy(b)
        out.append(np.ascontiguousarray(np.asarray(b, dtype=np.float64)))  # Intentional float64: the host sums of squares of the credit test
    return out


_DESIGN_MEMO: "collections.OrderedDict" = collections.OrderedDict()  # (content key) -> (q0, blocks): the target-free part of a partner design
_DESIGN_MEMO_LOCK = threading.RLock()  # reentrant: _trim_residual_memo takes it again under its callers' hold
#: Bytes of host memory the memo may hold. A count of 8 entries evicted a partner's design before the second dry run of the target-link choice asked for it again (28 forms x 2500 rows built and
#: copied back twice in a strict fit); the designs are a few MB each.
_DESIGN_MEMO_MAX_BYTES = 128 << 20  # the blocks are held on the card


def _memo_bytes(entry: tuple) -> int:
    """Host bytes of one memo entry ``(q0, blocks)``."""
    q0, blocks = entry
    return int(q0.nbytes) + sum(int(b.nbytes) for b in blocks)  # device bytes for a device-built design
_RESIDUAL_MEMO: "collections.OrderedDict" = collections.OrderedDict()  # (design key without the forms, target hash) -> the host residual
_RESIDUAL_MEMO_MAX_BYTES = 128 << 20  # host residuals of every (partner, target) of a fit: a few hundred at the usual sizes (an entry limit of 64 evicted residuals that were asked for again)
_DESIGN_PENDING: "dict[tuple, threading.Event]" = {}  # content key -> the event of the call building it


def _release_pending(key: tuple) -> None:
    """Wake the calls waiting for ``key`` (takes ``_DESIGN_MEMO_LOCK``; the caller must not hold it)."""
    with _DESIGN_MEMO_LOCK:
        event = _DESIGN_PENDING.pop(key, None)
    if event is not None:
        event.set()


def _design_key(x: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]", single: bool) -> tuple:
    """Content key of the target-free part of a partner design: the column, the main columns, the partner basis, the forms and the precision."""
    from mlframe.utils.disk_cache import hash_array_content

    # Intentional float64: the content key of the other columns does not depend on the storage dtype of the caller
    mains_key = hash_array_content(np.ascontiguousarray(np.column_stack([np.asarray(m, dtype=np.float64) for m in mains]))) if mains else 0
    return (hash_array_content(np.ascontiguousarray(x)), tuple(x.shape), mains_key, hash_array_content(np.ascontiguousarray(basis)), tuple(str(getattr(f, "name", f)) for f in forms), bool(single))


def _trim_residual_memo() -> None:
    """Drop the oldest host residuals while the memo holds more than ``_RESIDUAL_MEMO_MAX_BYTES`` (the newest one stays); takes ``_DESIGN_MEMO_LOCK`` (reentrant: the callers hold it
    already, so the insert and the trim are one step)."""
    with _DESIGN_MEMO_LOCK:
        held = sum(int(v.nbytes) for v in _RESIDUAL_MEMO.values())
        while len(_RESIDUAL_MEMO) > 1 and held > _RESIDUAL_MEMO_MAX_BYTES:
            _, dropped = _RESIDUAL_MEMO.popitem(last=False)  # evict-ok: memo of a pure function of (design, target); a miss recomputes the residual
            held -= int(dropped.nbytes)


def _residual_key(design_key: tuple) -> tuple:
    """The part of a design key the residual depends on: the residual projects the target off ``q0``, which is built from the column, the main columns and the partner basis, not from the forms."""
    return design_key[:4] + design_key[5:]


def _design_arrays_device_impl(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]") -> "tuple[np.ndarray, np.ndarray, list[np.ndarray]]":
    """The device version of :func:`design_arrays_host`: ``(q0, residual, blocks)`` as double precision host arrays; the form values are taken on the host (``apply_form`` is per form code) and uploaded once.

    The products and projections run in the project's critical dtype (``_crit_np_dtype``: float32 by default, double precision with ``MLFRAME_CRIT_DTYPE_RELAXED=0``); a float32 Gram resolves singular values only down to about
    1e-3 of the largest, so the rank tolerances of that case are ``_RANK_TOLS_F32``. The Gram matrices are decomposed on the host in double precision either way.
    """
    import cupy as cp

    from ._unary_credit_stats import apply_form

    single = np.dtype(_crit_np_dtype()) == np.dtype(np.float32)
    # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
    dt = cp.float32 if single else cp.float64
    tols = _RANK_TOLS_F32 if single else _RANK_TOLS
    n = x.shape[0]
    key = _design_key(x, mains, basis, forms, single)
    while True:
        with _DESIGN_MEMO_LOCK:
            hit = _DESIGN_MEMO.get(key)
            if hit is not None:
                _DESIGN_MEMO.move_to_end(key)
                break
            pending = _DESIGN_PENDING.get(key)
            if pending is None:
                # this call builds the design; a concurrent call for the same content (the dry runs of the target-link choice run side by side) waits for it instead of building
                # and copying back the same blocks a second time
                _DESIGN_PENDING[key] = threading.Event()
                break
        pending.wait()
    if hit is not None:
        # the partner design does not depend on the target: the dry runs of the target-link choice (the original and the linked target) and the passes of one fit share it, so only the residual is redone
        q0, blocks = hit
        yd = cp.asarray(y, dtype=dt)
        y_key = hash(np.ascontiguousarray(y).tobytes())
        with _DESIGN_MEMO_LOCK:
            residual_host = _RESIDUAL_MEMO.get((_residual_key(key), y_key))
        if residual_host is None:  # the dry runs of the target-link choice ask with the same target again: the residual is read back once per (design, target)
            residual = yd - q0 @ (q0.T @ yd)
            with audit_tag("credit_residual_host"):
                # Intentional float64: the shares computed from this residual are compared with the float64 null quantiles
                residual_host = cp.asnumpy(residual).astype(np.float64)
            with _DESIGN_MEMO_LOCK:
                _RESIDUAL_MEMO[(_residual_key(key), y_key)] = residual_host
                _trim_residual_memo()
        return q0, residual_host.copy(), list(blocks)
    # the target, the column, the partner's basis, the other columns and the values of every form are packed on the host into ONE row-major block of columns and uploaded once (five uploads a design, about 80 designs a
    # fit); the form values are taken on the host (``apply_form`` is per form code)
    k_basis, k_mains = int(basis.shape[1]), len(mains)
    packed = np.empty((2 + k_basis + k_mains + len(forms), n), dtype=np.dtype(dt))
    packed[0], packed[1] = y, x
    packed[2 : 2 + k_basis] = np.asarray(basis).T
    for i, m in enumerate(mains):
        packed[2 + k_basis + i] = m
    form_rows = 2 + k_basis + k_mains
    on_device_forms = bool(forms) and all(np.isfinite(float(f.fill)) for f in forms)
    if not on_device_forms:  # a legacy form without a fill keeps the host evaluation
        for i, form in enumerate(forms):
            packed[form_rows + i] = apply_form(form, x)
    block = cp.asarray(packed)
    yd, xd = block[0], block[1]
    if on_device_forms:  # every form of the column in ONE fused launch, from the column already on the card (``_unary_form_apply_gpu``)
        from ._unary_form_apply_gpu import apply_forms_dev

        block[form_rows:] = apply_forms_dev(xd, forms, real="float" if single else "double").astype(dt)
    bd = cp.ascontiguousarray(block[2 : 2 + k_basis].T)
    extended = cp.concatenate([cp.ones((n, 1), dtype=dt), bd], axis=1)  # (n, w): the column and its products with the partner's basis share this factor
    parts = [cp.ones((n, 1), dtype=dt)]
    if mains:
        parts.append(cp.ascontiguousarray(block[2 + k_basis : 2 + k_basis + k_mains].T))
    parts += [bd, xd[:, None] * extended]
    q0 = _orthonormal_columns(cp, cp.concatenate(parts, axis=1), tols)
    residual = yd - q0 @ (q0.T @ yd)
    fx = cp.ascontiguousarray(block[2 + k_basis + k_mains :].T)  # (n, forms)
    width = extended.shape[1]
    stacked = (fx[:, :, None] * extended[:, None, :]).reshape(n, len(forms) * width)
    stacked = stacked - stacked.mean(axis=0)
    stacked = stacked - q0 @ (q0.T @ stacked)
    blocks = _orthonormal_blocks(cp, cp.ascontiguousarray(stacked.reshape(n, len(forms), width).transpose(1, 0, 2)), tols)
    # Intentional float64: the Gram decomposition and rank decisions of the credit design run in double on the host
    with _DESIGN_MEMO_LOCK:
        _DESIGN_MEMO[key] = (q0, list(blocks))  # device arrays nobody writes to: shared, not copied
        while len(_DESIGN_MEMO) > 1 and sum(_memo_bytes(v) for v in _DESIGN_MEMO.values()) > _DESIGN_MEMO_MAX_BYTES:
            _DESIGN_MEMO.popitem(last=False)  # evict-ok: memo of a pure function of the design content; a miss rebuilds it (a build in flight is tracked apart, in _DESIGN_PENDING)
    _release_pending(key)
    residual_key = (_residual_key(key), hash(np.ascontiguousarray(y).tobytes()))
    with _DESIGN_MEMO_LOCK:
        known = _RESIDUAL_MEMO.get(residual_key)
    if known is not None:  # another form set of the same partner: the same projection of the same target, already read back
        return q0, known.copy(), blocks
    with audit_tag("credit_residual_host"):  # one column per partner: the residual whose shares the host test reads
        # Intentional float64: the shares computed from this residual are compared with the float64 null quantiles
        residual_host = cp.asnumpy(residual).astype(np.float64)
    with _DESIGN_MEMO_LOCK:
        _RESIDUAL_MEMO[residual_key] = residual_host.copy()
        _trim_residual_memo()
    return q0, residual_host, blocks  # q0 and the blocks stay on the card (host readers copy them through host_blocks / host_array)



def design_arrays_device(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[Any]") -> "tuple[np.ndarray, np.ndarray, list[np.ndarray]]":
    """:func:`_design_arrays_device_impl`; a failed build wakes the calls waiting for the same design (they then build it themselves or fall back)."""
    try:
        return _design_arrays_device_impl(x, y, mains, basis, forms)
    except BaseException:
        key = _design_key(x, mains, basis, forms, np.dtype(_crit_np_dtype()) == np.dtype(np.float32))
        _release_pending(key)
        raise

def _fits_device(n: int, n_forms: int, width: int) -> bool:
    """Whether the working set (the stacked blocks and a few copies of them, in double precision) fits ``_ROOM_SHARE`` of the room under this stage's pool limit."""
    import cupy as cp

    from ._device_sort_safe import device_room

    return bool(with_margin(8 * 5 * n * n_forms * width) <= device_room(cp))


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
    blocks = host_blocks(blocks)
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
