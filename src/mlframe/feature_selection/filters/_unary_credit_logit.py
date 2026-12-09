"""Linear-usability credit of a unary transform of one feature for a BINARY target: the logit-deviance version of ``_unary_credit_stats``.

The regression criterion (Pearson information with the residual) does not transplant to a class target (research tt_b1, 2026-11-24: it names the judge-best transform in 76 of 126 cases, ANOVA and Bhattacharyya
criteria 75 and 49, equal-width MI 70, rank-binned MI 31). The criterion that does is the DEVIANCE GAIN of a one-feature logit on ``f(x_j)`` with the score of the other selected columns as an OFFSET:
``LRT_f = 2 (ll1_f - ll0)``, in units of the held-out log-loss gain (in-sample ``LRT / 2n`` = held-out gain, 0.1228 against 0.1230 nats per row). It recognised the judge-best transform in 126 of 126 gain cases
(K = 2, 3, 5), accepted nothing harmful in 244 cases and had 3 false positives in 78 controls under the parametric-bootstrap null used here.

The null is a parametric bootstrap: classes are redrawn from the identity logit on ``[offset, x_j]`` (so the null keeps the signal the identity already explains) and the same maximum over candidates of
``LRT_f - LRT_id`` is taken. Only the one-feature logits are refitted per draw (the offset is the one fitted on the observed classes), which is what makes the null cheap.

Batching. Within a pass every column is tested against the design of the columns at the START of the pass (the verdicts of the pass are applied in column order after the tests), so all the columns of a pass
are one stacked batch: their candidates, offsets and bootstrap draws run through one Newton fit (``_newton_loglik`` with a per-candidate offset and per-candidate class vectors). The seeds of every column
and pass are drawn once up front, so a column's null does not depend on the other columns or on how the batch is split into groups. Decisions are replicated on a held-out half, batched the same way.
Multiclass targets are not handled here (the multinomial version is a follow-up).
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._fe_usability_signal import _crit_np_dtype
from ._unary_credit_logit_cuda import backend_choice
from ._unary_credit_stats import ALPHA, BATCH, CANDIDATES, MAX_DRAWS, MAX_ROWS, ColumnVerdict, UnaryForm, _split, apply_form, candidate_forms, gate_mask, simplest_tied
from ._oom_retry import oom_resilient, reraise_oom

#: Newton iterations of the one-feature logits (the problem is two-dimensional and well conditioned after standardising the candidate).
NEWTON_STEPS = 8
#: The bootstrap draws need less: a draw's maximum is compared with the observed one at the level of a permutation p-value, and five steps leave the deviance within 1e-3 of the converged one.
NULL_NEWTON_STEPS = 5
#: Elements (rows x candidates x draws) of one stacked null batch: bounds the working set of the Newton arrays (about 64 MB per float64 array at the cap).
BATCH_ELEMENTS = 8_000_000
logger = logging.getLogger(__name__)


@oom_resilient
def _device_module() -> Optional[Any]:
    """The cupy module when a CUDA device is usable and the device null is not switched off (``MLFRAME_FE_CREDIT_GPU=0``), else ``None``. Whether a call uses it is the kernel-tuning entry's decision
    (``_unary_credit_logit_cuda.backend_choice``)."""
    if os.environ.get("MLFRAME_FE_CREDIT_GPU", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    try:
        from ._batch_mi_noise_gate_kernels import cuda_available, cupy

        return cupy() if cuda_available() else None
    except Exception as exc:
        reraise_oom(exc)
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
    and of the device kernel: a Hessian ridge of 1e-9 on both diagonal terms, a determinant floored at 1e-12).

    ``offset`` is ``(rows,)`` (one offset for every candidate) or ``(rows, candidates)`` (one per candidate, the stacked batch of several columns); ``y_draws`` is ``(rows, draws)`` (shared by the
    candidates) or ``(rows, candidates, draws)`` (one class vector per candidate and draw)."""
    _n, k = z.shape
    d = y_draws.shape[-1]
    off = offset[:, None, None] if offset.ndim == 1 else offset[:, :, None]
    yz = y_draws[:, None, :] if y_draws.ndim == 2 else y_draws
    a = xp.zeros((k, d), dtype=dtype)
    b = xp.zeros((k, d), dtype=dtype)
    zz = z[:, :, None]
    for _ in range(steps):
        eta = off + a[None] + b[None] * zz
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
    eta1 = off + a[None] + b[None] * zz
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


@dataclass
class _Probe:
    """One column's test on a set of rows: the offset of the other columns, the standardised design (the identity first, then the forms), the gate of the forms and the identity model."""

    offset: np.ndarray  # (n,) linear predictor of the other columns
    z: np.ndarray  # (n, 1 + forms): the column itself and each candidate form, standardised
    forms: "list[UnaryForm]"
    gate: np.ndarray  # (forms,) bool: the base forms that enter the null
    p_id: np.ndarray  # (n,) fitted probabilities of the identity model: the classes of the null are drawn from it
    level: float
    seed: int


def _probe_logit_credit(x: np.ndarray, others: "list[np.ndarray]", y: np.ndarray, forms: "list[UnaryForm]", level: float, seed: int) -> _Probe:
    """The test design of one column ``x`` against ``others`` (the offset) for the binary classes ``y`` of the same rows."""
    # Intentional float64: log-likelihood and Newton statistics of the logit credit
    xf = np.asarray(x, dtype=np.float64)
    z = _standardise(stack_columns([xf] + [apply_form(f, x) for f in forms]))
    p_id = _sigmoid(_fit_offset_logit([*others, xf], y))
    return _Probe(_fit_offset_logit(others, y), z, forms, gate_mask(forms), p_id, level, seed)


def _observed_lrt(probes: "list[_Probe]", y: np.ndarray) -> "list[np.ndarray]":
    """Per probe, the deviance ``2 (ll_f - ll_zero)`` of the identity and of every form on the observed classes (one stacked Newton fit with a per-candidate offset)."""
    n = y.shape[0]
    offsets, designs, sizes = [], [], []
    for p in probes:
        k = p.z.shape[1]
        offsets.append(np.repeat(p.offset[:, None], k + 1, axis=1))
        designs.append(np.hstack([p.z, np.zeros((n, 1))]))  # the offset-plus-intercept model: a column of zeros
        sizes.append(k + 1)
    # Intentional float64: log-likelihood and Newton statistics of the logit credit
    ll = np.asarray(_newton_loglik(np.hstack(offsets), np.hstack(designs), y[:, None].astype(np.float64), NEWTON_STEPS, np.float64, np), dtype=np.float64)[:, 0]
    out, start = [], 0
    for size in sizes:
        seg = ll[start : start + size]
        start += size
        out.append(2.0 * (seg[:-1] - seg[-1]))
    return out


def _cost_groups(costs: "list[int]", budget: int) -> "list[list[int]]":
    """Consecutive groups of item indices whose summed cost stays within ``budget`` (a single item larger than the budget forms its own group)."""
    groups: "list[list[int]]" = []
    current: "list[int]" = []
    total = 0
    for i, cost in enumerate(costs):
        if current and total + cost > budget:
            groups.append(current)
            current, total = [], 0
        current.append(i)
        total += cost
    if current:
        groups.append(current)
    return groups


def _newton_batch(offset: np.ndarray, z: np.ndarray, y: np.ndarray, steps: int, dtype: type, cp: Optional[Any]) -> np.ndarray:
    """Log-likelihood ``(candidates, draws)`` of a stacked null batch on the device when ``cp`` is given and the tuning entry picks it, else on the host (the same arithmetic)."""
    if cp is not None and backend_choice(int(z.shape[0]), int(z.shape[1]), operands=(z,)) == "cuda":
        try:
            ll = _newton_loglik(cp.asarray(offset, dtype=dtype), cp.asarray(z, dtype=dtype), cp.asarray(y, dtype=dtype), steps, dtype, cp)
            return np.asarray(cp.asnumpy(ll), dtype=np.float64)  # Intentional float64: the statistic is compared with a threshold
        except Exception as exc:  # no device memory or a launch failure: the host runs this batch
            log_throttle(logger, "unary_credit_logit.device_batch", logging.WARNING, "logit credit: the device null batch failed (%r); the host runs it", exc)
    return np.asarray(_newton_loglik(offset.astype(dtype), z.astype(dtype), y.astype(dtype), steps, dtype, np), dtype=np.float64)  # Intentional float64: the statistic


def _null_gains(probes: "list[_Probe]", active: "list[int]", rngs: "list[np.random.Generator]", batch: int, cp: Optional[Any]) -> "dict[int, np.ndarray]":
    """``(gated forms, batch)`` null gains ``LRT_f - LRT_id`` of every active probe, one class vector per probe and draw; the probes run as stacked groups of the batch budget."""
    n = probes[active[0]].offset.shape[0]
    dtype = _crit_np_dtype()
    designs: "dict[int, tuple[np.ndarray, np.ndarray]]" = {}
    for i in active:
        p = probes[i]
        cols = np.concatenate([[0], 1 + np.flatnonzero(p.gate)]).astype(np.intp)
        designs[i] = (p.z[:, cols], p.gate)
    costs = [n * (designs[i][0].shape[1] + 1) * batch for i in active]
    out: "dict[int, np.ndarray]" = {}
    for group in _cost_groups(costs, BATCH_ELEMENTS):
        members = [active[g] for g in group]
        offs, zs, ys, sizes = [], [], [], []
        for i in members:
            p = probes[i]
            zn = designs[i][0]
            k = zn.shape[1] + 1  # the gated candidates and the identity, then the zero model
            # the classes of the null are drawn from the identity model of this probe, one stream per probe: the draws do not depend on the grouping
            draws = (rngs[i].random((n, batch)) < p.p_id[:, None]).astype(np.float64)  # Intentional float64: class vectors, exact 0 / 1
            offs.append(np.repeat(p.offset[:, None], k, axis=1))
            zs.append(np.hstack([zn, np.zeros((n, 1))]))
            ys.append(np.repeat(draws[:, None, :], k, axis=1))
            sizes.append(k)
        ll = _newton_batch(np.hstack(offs), np.hstack(zs), np.concatenate(ys, axis=1), NULL_NEWTON_STEPS, dtype, cp)
        start = 0
        for i, size in zip(members, sizes):
            seg = ll[start : start + size]
            start += size
            lrt = 2.0 * (seg[:-1] - seg[-1][None, :])
            out[i] = np.asarray(lrt[1:] - lrt[0][None, :])
    return out


def _credit_tests(probes: "list[_Probe]", y: np.ndarray) -> "list[tuple[int, float, float, float, float]]":
    """``(best candidate index, T, p, LRT_id, LRT_best)`` of every probe on the same rows and classes ``y``, tested as one stacked batch.

    ``T`` and the null draws are ``max_f (LRT_f - LRT_id)`` over the gated forms; the p-value is the permutation p-value of that maximum, decided at the probes' level with as few draws as needed
    (the rule of ``adaptive_max_pvalue``, applied to every probe at once, all probes sharing one level). Among the candidates the null spread cannot tell from the best, the simplest is reported.
    """
    if not probes:
        return []
    level = probes[0].level
    if any(p.level != level for p in probes):
        raise ValueError("credit tests of one batch share the level")
    observed = _observed_lrt(probes, y)
    gains = [o[1:] - o[0] for o in observed]
    targets = [float(g[p.gate].max()) if p.gate.any() else float("-inf") for g, p in zip(gains, probes)]
    rngs = [np.random.default_rng(p.seed) for p in probes]
    total = int(min(MAX_DRAWS, max(BATCH, np.ceil(2.0 / max(level, 1e-9)))))
    p_values = [1.0] * len(probes)
    exceed = [0] * len(probes)
    first: "dict[int, np.ndarray]" = {}
    active = [i for i, p in enumerate(probes) if p.gate.any()]
    cp = _device_module() if active else None
    done = 0
    while active and done < total:
        batch = min(BATCH, total - done)
        gains_by = _null_gains(probes, active, rngs, batch, cp)
        for i in active:
            null = gains_by[i]
            first.setdefault(i, null)
            exceed[i] += int((np.asarray(null.max(axis=0)) >= targets[i]).sum())
        done += batch
        still: "list[int]" = []
        for i in active:
            if (1.0 + exceed[i]) / (total + 1.0) > level:
                p_values[i] = (1.0 + exceed[i]) / (done + 1.0)
            else:
                still.append(i)
        active = still
    for i in active:
        p_values[i] = (1.0 + exceed[i]) / (done + 1.0)
    out: "list[tuple[int, float, float, float, float]]" = []
    for i, (g, p) in enumerate(zip(gains, probes)):
        slack = float(first[i].std(axis=1).max()) if i in first else 0.0
        best = simplest_tied(g, [f.name for f in p.forms], slack) if float(g.max()) > 0.0 else int(np.argmax(g))
        out.append((best, float(g[best]), p_values[i], float(observed[i][0]), float(observed[i][1 + best])))
    return out


def credit_columns_binary(
    X: np.ndarray,
    y: np.ndarray,
    *,
    candidates: "tuple[str, ...]" = CANDIDATES,
    alpha: float = ALPHA,
    seed: int = 0,
    passes: int = 2,
) -> "list[ColumnVerdict]":
    """One verdict per column of ``X`` for a binary target ``y`` in {0, 1}: which unary form, if any, a logistic head should use instead of the identity (same protocol as ``credit_columns``).

    Each pass tests all the columns at once against the design they had at the start of the pass; the verdicts are applied in column order after the pass. The null seeds of every pass and column are
    drawn once, up front, from ``seed``'s generator (one array of shape ``(passes, columns, 2)``: the discovery null and the held-out null)."""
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
    passes = max(1, passes)
    seeds = rng.integers(0, 2**63 - 1, size=(passes, m, 2))
    verdicts = [none] * m
    current = [X[:, j].copy() for j in range(m)]
    for pass_index in range(passes):
        if pass_index > 0 and not any(v.form is not None for v in verdicts):
            break  # nothing was credited, so the design of every column is the one the first pass tested
        design = list(current)  # the pass-start design: every column of the pass is tested against it
        live: "list[tuple[int, list[UnaryForm]]]" = []
        for j in range(m):
            raw = X[:, j]
            if not np.isfinite(raw).all():
                continue
            forms = candidate_forms(raw[disc], candidates)
            if forms:
                live.append((j, forms))
        if not live:
            continue
        discovery = [_probe_logit_credit(X[disc, j], [design[k][disc] for k in range(m) if k != j], y[disc], forms, alpha / m, int(seeds[pass_index, j, 0])) for j, forms in live]
        found = _credit_tests(discovery, y[disc])
        tested: "list[tuple[int, list[UnaryForm], int, float, float, float]]" = []
        for (j, forms), (best, gain, p_raw, lrt_id, lrt_best) in zip(live, found):
            if min(1.0, p_raw * m) > alpha or gain <= 0.0:
                current[j], verdicts[j] = X[:, j].copy(), none
                continue
            tested.append((j, forms, best, p_raw, lrt_id, lrt_best))
        held_probes = [
            _probe_logit_credit(X[held, j], [design[k][held] for k in range(m) if k != j], y[held], [forms[best]], alpha, int(seeds[pass_index, j, 1]))
            for j, forms, best, _p, _li, _lb in tested
        ]
        held_found = _credit_tests(held_probes, y[held])
        for (j, forms, best, p_raw, lrt_id, lrt_best), (_b, gain_h, p_h, lrt_id_h, lrt_best_h) in zip(tested, held_found):
            raw = X[:, j]
            form = forms[best]
            nats_per_row = (lrt_best_h - lrt_id_h) / (2.0 * held.size)
            if not (p_h <= alpha and gain_h > 0.0 and nats_per_row > 0.0):
                current[j], verdicts[j] = raw.copy(), none
                continue
            verdicts[j] = ColumnVerdict(form, (lrt_best - lrt_id) / (2.0 * disc.size), min(1.0, p_raw * m), True, nats_per_row, lrt_id, lrt_best)
            current[j] = apply_form(form, raw)
    return verdicts
