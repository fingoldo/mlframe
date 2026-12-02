"""GPU twin of the out-of-fold regression of the interaction credit (``_unary_credit_stats.fold_coefficients`` / ``fold_mae`` / ``_fold_sqerr_nb``).

For one column and one partner, every candidate form gives a design ``[base, f(x) block]`` whose base (intercept, other columns, the
partner's basis) is shared. The fold statistics of all forms are computed together: the Gram matrices of the training rows of each fold are
the totals minus the fold's own (as the host does), column-scaled, ridged by ``_GRAM_RIDGE`` and solved with one batched solve on the
device; the out-of-fold absolute and squared errors then come from the same coefficients. A form whose solve is not finite is reported
as ``None`` and the caller takes the host path for it (the host falls back to an SVD ``lstsq`` there).

Double precision throughout: the Gram and the solves decide the credit, so the critical dtype of the regression is kept (selection
equivalence with the host, checked in the parity test).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._ktc_fallback import ktc_device_chooser
from ._unary_credit_stats import _GRAM_RIDGE, OOF_FOLDS

#: rows x forms from which the batched fold fits run on the device by default. Measured on the 10000 x 5 fit (GTX 1050 Ti): the device batch made the fit 36.1 s against 30.4 s on the host
#: with the same selection, so the floor sits above any shape of that fit and the host loops run; ``MLFRAME_CREDIT_FOLDS_DEVICE=1`` forces the device, and a KTC sweep is needed before a default floor is set.
DEVICE_FALLBACK_ROWS = 10**12
#: no kernel-tuning entry yet: the floor above decides, as for the other modules without a tuned entry
_SPEC = None
folds_device_chosen = ktc_device_chooser(__name__, "credit_folds_backend", env="MLFRAME_CREDIT_FOLDS_DEVICE")


def fold_fits_dev(y_d: Any, base_d: Any, blocks_d: Any, folds: int = OOF_FOLDS) -> tuple:
    """``(mae, sqerr, ok)`` of the out-of-fold fits of ``F`` designs ``[base, blocks[f]]`` on the device.

    ``y_d`` ``(n,)``, ``base_d`` ``(n, p)`` shared by every form, ``blocks_d`` ``(F, n, w)``. Returns ``mae`` ``(F, folds)`` (the mean absolute out-of-fold error per fold, rows ``r`` with ``r % folds == f`` are fold ``f``),
    ``sqerr`` ``(F, n)`` (the pointwise out-of-fold squared error) and ``ok`` ``(F,)`` booleans (False where a fold's solve was not finite)."""
    import cupy as cp

    # Intentional float64: the Gram decomposition and the fold errors decide the credit; kept in double precision on the device
    y_d = cp.asarray(y_d, dtype=cp.float64)
    base_d = cp.asarray(base_d, dtype=cp.float64)
    blocks_d = cp.asarray(blocks_d, dtype=cp.float64)
    n = int(y_d.shape[0])
    F = int(blocks_d.shape[0])
    p = int(base_d.shape[1])
    D = cp.concatenate([cp.broadcast_to(base_d[None], (F, n, p)), blocks_d], axis=2)  # (F, n, K)
    K = int(D.shape[2])
    rows = cp.arange(n)
    M = cp.stack([(rows % folds == f).astype(cp.float64) for f in range(folds)])  # (folds, n): the test fold of each row
    # The fold of row ``r`` is ``r % folds``: with the rows padded to ``m * folds`` (zero rows add nothing to a Gram or a right-hand side), row ``i * folds + f`` is entry ``i`` of fold ``f``,
    # so every fold's Gram is one batched matmul over the reshaped rows (no (F, folds, n, K) intermediate, one GEMM batch of F * folds products).
    m = -(-n // folds)
    pad = m * folds - n
    D_pad = cp.pad(D, ((0, 0), (0, pad), (0, 0)))
    y_pad = cp.pad(y_d, (0, pad))
    Dr = D_pad.reshape(F, m, folds, K).transpose(0, 2, 1, 3)  # (F, folds, m, K)
    Dr_t = Dr.transpose(0, 1, 3, 2)  # (F, folds, K, m)
    gram_fold = cp.matmul(Dr_t, Dr)  # (F, folds, K, K) Gram of each test fold
    yr = y_pad.reshape(m, folds).T  # (folds, m)
    rhs_fold = cp.matmul(Dr_t, yr[None, :, :, None])[..., 0]  # (F, folds, K)
    gram_all = gram_fold.sum(axis=1)  # (F, K, K)
    rhs_all = rhs_fold.sum(axis=1)  # (F, K)
    gram = gram_all[:, None] - gram_fold  # training Gram of each fold
    b = rhs_all[:, None] - rhs_fold
    diag = cp.einsum("Ffkk->Ffk", gram)
    scale = cp.sqrt(cp.maximum(diag, 1e-300))
    scaled = gram / (scale[..., :, None] * scale[..., None, :]) + _GRAM_RIDGE * cp.eye(K, dtype=cp.float64)
    coef = cp.linalg.solve(scaled, (b / scale)[..., None])[..., 0] / scale  # (F, folds, K)
    finite = cp.isfinite(coef).all(axis=(1, 2))
    pred = cp.einsum("Frk,Ffk->Ffr", D, coef)  # (F, folds, n): every fold's model on every row
    err = y_d[None, None, :] - pred
    in_fold = M[None]  # (1, folds, n)
    counts = cp.maximum(M.sum(axis=1), 1.0)  # (folds,)
    mae = cp.sum(in_fold * cp.abs(err), axis=2) / counts[None]  # (F, folds)
    sqerr = cp.sum(in_fold * err * err, axis=1)  # (F, n): each row's own fold model
    return mae, sqerr, finite


def fold_gains_dev(mae_id: Any, mae_form: Any) -> Any:
    """The out-of-fold relative MAE reduction of each form against the identity block, per fold (``oof_fold_gains_interaction``'s formula)."""
    import cupy as cp

    return (mae_id[None] - mae_form) / cp.maximum(mae_id[None], 1e-300)


def unavailable(ok: Any) -> np.ndarray:
    """Host boolean of the forms whose device solve was not finite (the caller reruns those on the host)."""
    return ~np.asarray(ok.get() if hasattr(ok, "get") else ok, dtype=bool)


__all__ = ["fold_fits_dev", "fold_gains_dev", "unavailable"]
