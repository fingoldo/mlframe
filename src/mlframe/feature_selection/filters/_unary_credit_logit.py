"""Linear-usability credit of a unary transform of one feature for a BINARY target: the logit-deviance version of ``_unary_credit_stats``.

The regression criterion (Pearson information with the residual) does not transplant to a class target (research tt_b1, 2026-11-24: it names the judge-best transform in 76 of 126 cases, ANOVA and Bhattacharyya
criteria 75 and 49, equal-width MI 70, rank-binned MI 31). The criterion that does is the DEVIANCE GAIN of a one-feature logit on ``f(x_j)`` with the score of the other selected columns as an OFFSET:
``LRT_f = 2 (ll1_f - ll0)``, in units of the held-out log-loss gain (in-sample ``LRT / 2n`` = held-out gain, 0.1228 against 0.1230 nats per row). It recognised the judge-best transform in 126 of 126 gain cases
(K = 2, 3, 5), accepted nothing harmful in 244 cases and had 3 false positives in 78 controls under the parametric-bootstrap null used here.

The null is a parametric bootstrap: classes are redrawn from the identity logit on ``[offset, x_j]`` (so the null keeps the signal the identity already explains) and the same maximum over candidates of
``LRT_f - LRT_id`` is taken. Only the one-feature logits are refitted per draw (the offset is the one fitted on the observed classes), which is what makes the null cheap: every Newton step is one pass over
``(rows, candidates, draws)``. Decisions are replicated on a held-out half. Multiclass targets are not handled here (the multinomial version is a follow-up).
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
import os
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._fe_usability_signal import _crit_np_dtype
from ._unary_credit_logit_cuda import backend_choice, draw_classes, fits_device, loglik_host, try_loglik_device
from ._unary_credit_stats import ALPHA, BATCH, CANDIDATES, MAX_ROWS, ColumnVerdict, UnaryForm, _split, adaptive_max_pvalue, apply_form, candidate_forms, gate_mask, simplest_tied

#: Newton iterations of the one-feature logits (the problem is two-dimensional and well conditioned after standardising the candidate).
NEWTON_STEPS = 8
#: The bootstrap draws need less: a draw's maximum is compared with the observed one at the level of a permutation p-value, and five steps leave the deviance within 1e-3 of the converged one.
NULL_NEWTON_STEPS = 5
logger = logging.getLogger(__name__)


def _device_module() -> Optional[Any]:
    """The cupy module when a CUDA device is usable and the device null is not switched off (``MLFRAME_FE_CREDIT_GPU=0``), else ``None``. Whether a call uses it is the kernel-tuning entry's decision
    (``_unary_credit_logit_cuda.backend_choice``)."""
    if os.environ.get("MLFRAME_FE_CREDIT_GPU", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    try:
        from ._batch_mi_noise_gate_kernels import cuda_available, cupy

        return cupy() if cuda_available() else None
    except Exception as exc:
        log_throttle(logger, "unary_credit_logit.device_module", logging.WARNING, "logit credit: the CUDA device probe failed (%r); the host null runs", exc)
        return None


def _sigmoid(eta: Any, xp: Any = np) -> Any:
    """Overflow-safe logistic function (``xp`` is numpy or cupy)."""
    return 0.5 * (1.0 + xp.tanh(0.5 * eta))


def _fit_offset_logit(columns: "list[np.ndarray]", y: np.ndarray) -> np.ndarray:
    """Linear predictor (n,) of a lightly ridged logistic regression of ``y`` on the intercept and ``columns`` (standardised), by Newton; the intercept-only logit when there are no columns."""
    n = y.shape[0]
    if columns:
        # Intentional float64: log-likelihood and Newton statistics of the logit credit
        z = stack_columns(columns).astype(np.float64)
        z = (z - z.mean(axis=0)) / np.where(z.std(axis=0) > 0, z.std(axis=0), 1.0)
        design = stack_columns([np.ones(n), z])
    else:
        design = np.ones((n, 1))
    beta = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * 1e-6 * n
    penalty[0, 0] = 0.0
    for _ in range(25):
        p = _sigmoid(design @ beta)
        grad = design.T @ (y - p) - penalty @ beta
        hess = (design * (p * (1.0 - p))[:, None]).T @ design + penalty + 1e-9 * np.eye(design.shape[1])
        step = np.linalg.solve(hess, grad)
        beta += step
        if float(np.abs(step).max()) < 1e-8:
            break
    return design @ beta


def _newton_loglik(offset: Any, z: Any, y_draws: Any, steps: int, dtype: type, xp: Any) -> Any:
    """Log-likelihood ``(candidates, draws)`` of the logit ``offset + a + b z`` fitted by ``steps`` Newton steps for every column of ``z`` and every class vector of ``y_draws`` (the arithmetic of the njit twin
    and of the device kernel: a Hessian ridge of 1e-9 on both diagonal terms, a determinant floored at 1e-12)."""
    _n, k = z.shape
    d = y_draws.shape[1]
    a = xp.zeros((k, d), dtype=dtype)
    b = xp.zeros((k, d), dtype=dtype)
    yz = y_draws[:, None, :]
    zz = z[:, :, None]
    for _ in range(steps):
        eta = offset[:, None, None] + a[None] + b[None] * zz
        p = _sigmoid(eta, xp)
        resid = yz - p
        w = p * (1.0 - p)
        g_a = resid.sum(axis=0)
        g_b = (resid * zz).sum(axis=0)
        h_aa = w.sum(axis=0) + 1e-9
        h_ab = (w * zz).sum(axis=0)
        h_bb = (w * zz * zz).sum(axis=0) + 1e-9
        det = h_aa * h_bb - h_ab * h_ab  # moment-ok: the determinant of the 2 x 2 Newton Hessian of a logit on standardised columns, not a variance built from raw power sums
        det = xp.where(xp.abs(det) < 1e-12, 1e-12, det)
        a = a + (h_bb * g_a - h_ab * g_b) / det
        b = b + (h_aa * g_b - h_ab * g_a) / det
    eta1 = offset[:, None, None] + a[None] + b[None] * zz
    return (yz * eta1 - xp.logaddexp(0.0, eta1)).sum(axis=0)


# Intentional float64: log-likelihood and Newton statistics of the logit credit
def _deviance(offset: Any, z: Any, y_draws: Any, steps: int = NEWTON_STEPS, dtype: type = np.float64, xp: Any = np) -> Any:
    """``LRT`` of every candidate (columns of ``z``, standardised) for every class vector (columns of ``y_draws``): shape (candidates, draws).

    Per candidate and draw the logit ``offset + a + b z`` is fitted by Newton (all pairs at once) and compared with the offset-plus-intercept model, which is the same fit on a column of zeros (as the njit twin
    and the device kernel take it). ``dtype`` is the precision of the (rows, candidates, draws) arrays: the bootstrap null runs in float32 (half the memory traffic of the elementwise passes that dominate the
    cost). ``xp`` is numpy or cupy: with cupy the arrays are device arrays and so is the result."""
    offset, z, y_draws = offset.astype(dtype, copy=False), z.astype(dtype, copy=False), y_draws.astype(dtype, copy=False)
    ll1 = _newton_loglik(offset, z, y_draws, steps, dtype, xp)
    ll0 = _newton_loglik(offset, xp.zeros((z.shape[0], 1), dtype=dtype), y_draws, steps, dtype, xp)
    # Intentional float64: log-likelihood and Newton statistics of the logit credit
    return (2.0 * (ll1 - ll0)).astype(np.float64)


def _standardise(values: np.ndarray) -> np.ndarray:
    """Candidate columns scaled to zero mean and unit variance (a constant column stays at zero)."""
    values = values - values.mean(axis=0)
    sd = values.std(axis=0)
    return np.asarray(values / np.where(sd > 0, sd, 1.0))


def _test_column(
    x: np.ndarray, y: np.ndarray, others: "list[np.ndarray]", forms: "list[UnaryForm]", level: float, rng: np.random.Generator
) -> "tuple[int, float, float, float, float]":
    """``(best candidate index, T, p, LRT_id, LRT_best)`` of one column with the other columns as an offset; T and the null draws are ``max_f (LRT_f - LRT_id)``, the p-value is decided at ``level`` with as
    few bootstrap draws as needed (``adaptive_max_pvalue``); among candidates tied with the best, the simplest is reported."""
    n = x.shape[0]
    offset = _fit_offset_logit(others, y)
    # Intentional float64: log-likelihood and Newton statistics of the logit credit
    z = _standardise(stack_columns([np.asarray(x, dtype=np.float64)] + [apply_form(f, x) for f in forms]))
    zero_row = np.zeros((1, n))
    # the observed log-likelihoods: every candidate row of z and, as the last row, the offset-plus-intercept model (a row of zeros), all fitted by the njit twin of the device kernel
    ll_obs = loglik_host(offset, np.vstack([z.T, zero_row]), y[None, :], NEWTON_STEPS)[:, 0]
    observed = 2.0 * (ll_obs[:-1] - ll_obs[-1])
    gains = observed[1:] - observed[0]
    # the classes redrawn from the identity logit on [offset, x]
    # Intentional float64: log-likelihood and Newton statistics of the logit credit
    p_id = _sigmoid(_fit_offset_logit([*others, np.asarray(x, dtype=np.float64)], y))

    first_batch: "list[np.ndarray]" = []
    gate = gate_mask(forms)
    z_gate = z[:, np.concatenate([[True], gate])]  # the identity and the base forms: a scaled variant competes for the name, not for the significance, so its column is not in the null
    crit = _crit_np_dtype()
    rows = np.ascontiguousarray(np.vstack([z_gate.T, zero_row]).astype(crit))  # (candidates + the zero row, n)
    offset_c = offset.astype(crit)

    cp = _device_module() if backend_choice(n, rows.shape[0], operands=(rows,)) == "cuda" else None
    device: "dict[str, Any]" = {}
    if cp is not None and fits_device(cp, n, rows.shape[0], BATCH, np.dtype(crit).itemsize):
        try:
            device = {"offset": cp.asarray(offset_c), "z": cp.asarray(rows), "p": cp.asarray(p_id, dtype=cp.float32), "rng": cp.random.default_rng(int(rng.integers(0, 2**31 - 1)))}
        except Exception as exc:  # no device memory for the columns: the host null
            log_throttle(logger, "unary_credit_logit.device_upload", logging.WARNING, "logit credit: the device null is unavailable (%r); the host null runs", exc)
            device = {}

    def null_gains(k: int) -> np.ndarray:
        """``(candidates - 1, k)`` null gains ``LRT_f - LRT_id`` over ``k`` bootstrap class vectors."""
        if device and cp is not None:
            ll = try_loglik_device(cp, device["offset"], device["z"], draw_classes(cp, device["rng"], device["p"], k), NULL_NEWTON_STEPS)
            if ll is not None:
                lrt = 2.0 * (ll[:-1] - ll[-1][None, :])
                return np.asarray(cp.asnumpy(lrt[1:] - lrt[0][None, :]))
            device.clear()  # this and every later batch of the column run on the host
        ll = loglik_host(offset_c, rows, (rng.random((k, n)) < p_id[None, :]).astype(np.uint8), NULL_NEWTON_STEPS)
        lrt = 2.0 * (ll[:-1] - ll[-1][None, :])
        return np.asarray(lrt[1:] - lrt[0][None, :])

    def draw_maxima(k: int) -> np.ndarray:
        """``k`` null values of ``max_f (LRT_f - LRT_id)`` over bootstrap class vectors."""
        gains_k = null_gains(k)
        if not first_batch:
            first_batch.append(gains_k)
        return np.asarray(gains_k.max(axis=0))

    p = adaptive_max_pvalue(float(gains[gate].max()), draw_maxima, level)
    slack = float(first_batch[0].std(axis=1).max()) if first_batch else 0.0
    best = simplest_tied(gains, [f.name for f in forms], slack) if float(gains.max()) > 0.0 else int(np.argmax(gains))
    return best, float(gains[best]), p, float(observed[0]), float(observed[1 + best])


def credit_columns_binary(
    X: np.ndarray,
    y: np.ndarray,
    *,
    candidates: "tuple[str, ...]" = CANDIDATES,
    alpha: float = ALPHA,
    seed: int = 0,
    passes: int = 2,
) -> "list[ColumnVerdict]":
    """One verdict per column of ``X`` for a binary target ``y`` in {0, 1}: which unary form, if any, a logistic head should use instead of the identity (same protocol as ``credit_columns``)."""
    # Intentional float64: log-likelihood and Newton statistics of the logit credit
    X = np.asarray(X, dtype=np.float64)
    # Intentional float64: log-likelihood and Newton statistics of the logit credit
    y = np.asarray(y, dtype=np.float64)
    n, m = X.shape
    rng = np.random.default_rng(seed)
    if n > MAX_ROWS:
        keep = np.sort(rng.choice(n, MAX_ROWS, replace=False))
        X, y = X[keep], y[keep]
        n = MAX_ROWS
    none = ColumnVerdict(None, 0.0, 1.0, False, 0.0, 0.0, 0.0)
    if n < 600 or m == 0 or set(np.unique(y)) - {0.0, 1.0} or min(float(y.mean()), 1.0 - float(y.mean())) < 0.02:
        return [none] * m
    disc, held = _split(n, rng)
    verdicts = [none] * m
    current = [X[:, j].copy() for j in range(m)]
    for _pass in range(max(1, passes)):
        if _pass > 0 and not any(v.form is not None for v in verdicts):
            break  # nothing was credited, so the design of every column is the one the first pass tested
        for j in range(m):
            raw = X[:, j]
            if not np.isfinite(raw).all():
                continue
            forms = candidate_forms(raw[disc], candidates)
            if not forms:
                continue
            best, gain, p_raw, lrt_id, lrt_best = _test_column(raw[disc], y[disc], [current[k][disc] for k in range(m) if k != j], forms, alpha / m, rng)
            if min(1.0, p_raw * m) > alpha or gain <= 0.0:
                current[j], verdicts[j] = raw.copy(), none
                continue
            form = forms[best]
            _, gain_h, p_h, lrt_id_h, lrt_best_h = _test_column(raw[held], y[held], [current[k][held] for k in range(m) if k != j], [form], alpha, rng)
            nats_per_row = (lrt_best_h - lrt_id_h) / (2.0 * held.size)
            if not (p_h <= alpha and gain_h > 0.0 and nats_per_row > 0.0):
                current[j], verdicts[j] = raw.copy(), none
                continue
            verdicts[j] = ColumnVerdict(form, (lrt_best - lrt_id) / (2.0 * disc.size), min(1.0, p_raw * m), True, nats_per_row, lrt_id, lrt_best)
            current[j] = apply_form(form, raw)
    return verdicts
