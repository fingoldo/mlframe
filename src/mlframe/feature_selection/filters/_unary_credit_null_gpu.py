"""The sign-flip null of the interaction credit on the device.

``_PartnerDesign.null_scores`` of ``_unary_credit_interaction`` re-projects ``k`` sign-flipped residuals on the complement of a partner's design and scores each of them against the orthonormal block of every
candidate form: about ``n * (r0 + sum of block ranks) * k`` multiply-adds per call, two to three gigaflops at 10000 rows and a few hundred draws, 14 s of a 70 s fit of 10000 x 5 on the host (double-precision numpy). The device
runs it in float32 (the card's float32 rate is 32 times its double-precision rate; the scores are shares in [0, 1] compared with an observed share, so a relative error of 1e-6 moves a p-value only for a tie): the
design (``q0``, every block stacked into one matrix, the form-to-column map) is uploaded once per design, the sign matrix once per draw call (the same for all partners), and the result is a ``(forms, k)`` matrix.

The device answers when the kernel-tuning entry ``credit_null_backend`` (work = rows x draws) says so, else from the ``DEVICE_FALLBACK_ROWS`` floor; a card without room for the working set, or any device error, leaves the
host path to answer. ``MLFRAME_CREDIT_NULL_DEVICE=0|1`` forces a side.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np
from ._device_budget import with_margin

from ._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback

logger = logging.getLogger(__name__)

__all__ = ["null_scores_dispatch", "null_scores_host", "null_scores_device", "null_max_over_designs", "credit_null_device_chosen"]

#: rows x draws from which the device runs before a sweep has run: measured at 10000 rows, 15 + 20 x 9 columns, the device beats the host from 25 draws (4.8 against 18.8 ms a call), 100 draws 3.1 against 68.9 ms.
DEVICE_FALLBACK_ROWS = 100_000
_SWEEP_ROWS_OF_FRAME = 10_000
_SWEEP_ROWS = [_SWEEP_ROWS_OF_FRAME * k for k in (32, 128, 512, 2048)]
_SALT = 1
#: share of the device room the working set may take.


def null_scores_host(residual: np.ndarray, q0: np.ndarray, blocks: "list[np.ndarray]", signs: np.ndarray) -> np.ndarray:
    """Float64 reference: the share of every sign-flipped residual (columns of ``signs``) that each form's orthonormal block explains after the residual is projected off ``q0``: ``(forms, draws)``."""
    draws = residual[:, None] * signs
    draws = draws - q0 @ (q0.T @ draws)
    norms = np.maximum(np.einsum("ij,ij->j", draws, draws), 1e-300)
    return np.array([((q.T @ draws) ** 2).sum(axis=0) / norms for q in blocks])


_DEVICE_STATE = "_null_device_state"


def _state(design: Any) -> tuple:
    """The device copies of a design (``q0``, the stacked blocks, the 0/1 map from stacked columns to forms, the residual), built on first use and kept on the design."""
    import cupy as cp

    st = getattr(design, _DEVICE_STATE, None)
    if st is None:
        widths = [int(q.shape[1]) for q in design.blocks]
        stacked = [q for q in design.blocks if q.shape[1]]
        on_card = bool(stacked) and hasattr(stacked[0], "__cuda_array_interface__")  # a device-built design: stacked where its blocks are, no round trip
        q_all = (cp.concatenate(stacked, axis=1) if on_card else np.concatenate(stacked, axis=1)) if stacked else np.empty((design.q0.shape[0], 0))
        seg = np.zeros((q_all.shape[1], len(widths)), dtype=np.float32)
        col = 0
        for f, w in enumerate(widths):
            seg[col : col + w, f] = 1.0
            col += w
        st = (
            cp.asarray(design.q0, dtype=cp.float32),
            cp.asarray(q_all, dtype=cp.float32),
            cp.asarray(seg),
            cp.asarray(design.residual, dtype=cp.float32),
            len(widths),
        )
        setattr(design, _DEVICE_STATE, st)
    return st


#: the last sign matrix handed to the device: ``(host array, device copy)`` (the draw call gives the same array to every partner, so it is uploaded once).
_LAST_SIGNS = threading.local()  # one cache per thread: the dry runs of the target-link choice and the partner designs run on threads


def _signs_on_device(signs: np.ndarray) -> Any:
    """The sign matrix as a float32 device array, uploaded once per draw call (the partners of one call share the array object)."""
    import cupy as cp

    if isinstance(signs, cp.ndarray):  # drawn on the card already (``device_signs``): no host round trip, the float32 copy is the array itself
        return signs.astype(cp.float32, copy=False)
    last = getattr(_LAST_SIGNS, "pair", None)
    if last is None or last[0] is not signs:
        # the signs are +-1, exact in int8: the upload is a quarter of the float32 copy, and the card converts it once for the products (the values are the same)
        small = cp.asarray(np.asarray(signs, dtype=np.int8))
        last = (signs, small.astype(cp.float32))
        _LAST_SIGNS.pair = last
    return last[1]


def _fits_device(design: Any, draws: int) -> bool:
    """Whether the working set (the design, the sign matrix, the projected draws and their block products) fits ``_ROOM_SHARE`` of the room under this stage's pool limit."""
    import cupy as cp

    from ._device_sort_safe import device_room

    n = int(design.q0.shape[0])
    width = int(design.q0.shape[1]) + sum(int(q.shape[1]) for q in design.blocks)
    need = 4 * (n * width + 3 * n * int(draws) + width * int(draws))
    return bool(with_margin(need) <= device_room(cp))


def _null_scores_device_array(design: Any, signs: np.ndarray) -> Any:
    """The ``(forms, draws)`` float32 null scores of a design as a DEVICE array (the draws projected off ``q0``, scored against the stacked blocks, summed per form by the segment map)."""
    import cupy as cp

    q0, q_all, seg, residual, n_forms = _state(design)
    s = _signs_on_device(signs)
    if q_all.shape[1] == 0:
        return cp.zeros((n_forms, signs.shape[1]), dtype=cp.float32)
    draws = residual[:, None] * s
    draws -= q0 @ (q0.T @ draws)
    norms = cp.maximum((draws * draws).sum(axis=0), np.float32(1e-30))
    t = q_all.T @ draws
    return (seg.T @ (t * t)) / norms


def null_scores_device(design: Any, signs: np.ndarray) -> np.ndarray:
    """Float32 device version of :func:`null_scores_host` for a design (``q0``, ``blocks``, ``residual``): ``(forms, draws)`` in double precision on the host."""
    import cupy as cp

    out = _null_scores_device_array(design, signs)
    from ._gpu_strict_fe._audit import audit_tag

    with audit_tag("credit_null_scores_host"):  # the (forms, draws) result: the host quantile test reads it
        return np.asarray(cp.asnumpy(out), dtype=np.float64)  # Intentional float64: the scores are compared with the float64 observed shares


def device_signs(k: int, n: int, seed: int) -> Any:
    """``(n, k)`` +-1 sign matrix drawn on the card from a counter-based generator (cupy's Philox, keyed by ``seed``): the same distribution as the host draw, not the same values (selection-equivalent)."""
    import cupy as cp

    rs = cp.random.RandomState(seed=int(seed) & 0xFFFFFFFF)
    return (rs.randint(0, 2, size=(n, int(k)), dtype=cp.int8) * 2 - 1).astype(cp.float32)


def null_max_over_designs(designs: "list[Any]", signs: np.ndarray, gate: np.ndarray, gate_cache: "dict | None" = None) -> "np.ndarray | None":
    """``(draws,)`` maximum, over the designs and the forms of ``gate``, of the null scores; ``None`` when this route does not apply (a design built on the host, the device forced off, a design that does not fit
    the card, any device failure: the caller scores design by design).

    The designs are scored on the card and the maximum is taken there: the per-design ``(forms, draws)`` matrices were each copied back only for the host to take a maximum over them (one read a design and a
    draw call, 700 in a 10000 x 5 fit). The values are those of the per-design route: the same float32 scores, and a maximum commutes with the widening to double.

    ``gate_cache`` is a dict the caller keeps for one column test: the device copy of the gated form indices is uploaded once into it."""
    if not designs or os.environ.get("MLFRAME_CREDIT_NULL_DEVICE", "").strip() == "0":
        return None
    if not all(d.blocks and hasattr(d.blocks[0], "__cuda_array_interface__") for d in designs):
        return None
    try:
        import cupy as cp

        draws = int(signs.shape[1])
        if not all(_fits_device(d, draws) for d in designs):
            return None
        stacked = cp.stack([_null_scores_device_array(d, signs) for d in designs])  # (designs, forms, draws)
        cache = gate_cache if gate_cache is not None else {}
        if "index" not in cache:
            cache["index"] = cp.asarray(np.flatnonzero(gate))
        top = stacked[:, cache["index"]].max(axis=(0, 1))
        from ._gpu_strict_fe._audit import audit_tag

        with audit_tag("credit_null_scores_host"):  # the (draws,) maxima: the adaptive p-value reads them
            return np.asarray(cp.asnumpy(top), dtype=np.float64)  # Intentional float64: the maxima are compared with the float64 observed shares
    except Exception as exc:
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "credit_null_max_device_failed", logging.WARNING, "credit null maxima: the device path failed (%s: %s); the designs are scored one by one", type(exc).__name__, exc)
        return None


def _host_state(design: Any) -> tuple:
    """The blocks of a design stacked into one transposed matrix (one product for every form, 2 to 3 times the per-form products) and the first column of each non-empty form, kept on the design."""
    st = getattr(design, "_null_host_state", None)
    if st is None:
        from ._unary_credit_design_gpu import host_blocks

        blocks = host_blocks(design.blocks)
        widths = [int(q.shape[1]) for q in blocks]
        stacked = [q for q in blocks if q.shape[1]]
        q_t = np.ascontiguousarray(np.concatenate(stacked, axis=1).T) if stacked else np.empty((0, design.q0.shape[0]))
        nonempty = [f for f, w in enumerate(widths) if w]
        offsets = np.cumsum([0] + [widths[f] for f in nonempty[:-1]]).astype(np.int64) if nonempty else np.empty(0, dtype=np.int64)
        st = (q_t, offsets, np.asarray(nonempty, dtype=np.int64), len(widths))
        design._null_host_state = st
    return st


def null_scores_host_stacked(design: Any, signs: np.ndarray) -> np.ndarray:
    """:func:`null_scores_host` of a design through its stacked blocks: the same ``(forms, draws)`` matrix up to double-precision rounding."""
    q_t, offsets, nonempty, n_forms = _host_state(design)
    out = np.zeros((n_forms, signs.shape[1]))
    if q_t.shape[0] == 0:
        return out
    from ._unary_credit_design_gpu import host_array

    q0 = host_array(design.q0)
    draws = design.residual[:, None] * signs
    draws -= q0 @ (q0.T @ draws)
    norms = np.maximum(np.einsum("ij,ij->j", draws, draws), 1e-300)
    t = q_t @ draws
    out[nonempty] = np.add.reduceat(t * t, offsets, axis=0) / norms
    return out


def null_scores_dispatch(design: Any, signs: np.ndarray) -> np.ndarray:
    """``(forms, draws)`` null scores of a design: on the device when the tuning entry (or the floor) chooses it and the working set fits, else on the host; a device failure falls back to the host."""
    n, k = int(signs.shape[0]), int(signs.shape[1])
    resident = bool(design.blocks) and hasattr(design.blocks[0], "__cuda_array_interface__")
    forced_host = os.environ.get("MLFRAME_CREDIT_NULL_DEVICE", "").strip() == "0"
    # a device-built design keeps its blocks on the card: the host path would first copy all of them back (97 MB in a strict 30000-row fit), so it runs where the blocks are unless forced
    if (resident and not forced_host) or credit_null_device_chosen(n, k, operands=(design.blocks[0],) if design.blocks else None):
        try:
            if _fits_device(design, k):
                return null_scores_device(design, signs)
        except Exception as exc:
            from mlframe.utils.log_throttle import log_throttle

            log_throttle(logger, "credit_null_device_failed", logging.WARNING, "credit null scores: the device path failed (%s: %s); the host answers", type(exc).__name__, exc)
    return null_scores_host_stacked(design, signs)


def _sweep_inputs(dims: dict) -> tuple:
    """A design of ``_SWEEP_ROWS_OF_FRAME`` rows (``q0`` of 15 columns, 20 form blocks of 9) and ``dims["n_samples"] // rows`` sign vectors."""
    n = _SWEEP_ROWS_OF_FRAME
    k = max(1, int(dims["n_samples"]) // n)
    rng = np.random.default_rng(0)
    q0 = np.linalg.qr(rng.standard_normal((n, 15)))[0]
    blocks = [np.linalg.qr(rng.standard_normal((n, 9)))[0] for _ in range(20)]
    residual = rng.standard_normal(n)
    residual = residual - q0 @ (q0.T @ residual)
    return residual, q0, blocks, rng.choice([-1.0, 1.0], size=(n, k))


class _SweepDesign:
    """The three arrays a design carries, for the sweep."""

    def __init__(self, residual: np.ndarray, q0: np.ndarray, blocks: "list[np.ndarray]") -> None:
        self.residual, self.q0, self.blocks = residual, q0, blocks


def _sweep_host(residual: np.ndarray, q0: np.ndarray, blocks: "list[np.ndarray]", signs: np.ndarray) -> np.ndarray:
    """The host reference on the sweep inputs."""
    return null_scores_host(residual, q0, blocks, signs)


def _sweep_device(residual: np.ndarray, q0: np.ndarray, blocks: "list[np.ndarray]", signs: np.ndarray) -> np.ndarray:
    """The device path on the sweep inputs (the design upload is part of what a fresh design costs)."""
    return null_scores_device(_SweepDesign(residual, q0, blocks), signs)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="credit_null_backend",
        variant_fns=(null_scores_host, null_scores_device),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=2e-3, atol=2e-5, residency=False),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="credit_null_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for credit_null_backend failed: %s", e)
    _SPEC = None

credit_null_device_chosen = ktc_device_chooser(__name__, "credit_null_backend", env="MLFRAME_CREDIT_NULL_DEVICE", pairs=True)
