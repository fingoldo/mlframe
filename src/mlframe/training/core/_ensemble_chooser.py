"""Leaf helper for the ensemble winner-selection rule.

Holds ``_ENSEMBLE_RANK_METRIC_CANDIDATES`` plus ``_read_ensemble_metric`` and
``_choose_ensemble_flavour``. Lives in its own module so callers in
``_phase_train_one_target`` and ``_phase_train_one_target_ensembling`` can
both top-level import without forming an import cycle through the parent
``_phase_train_one_target`` (which historically housed these helpers and
required a lazy in-function import from the ensembling sibling).

Parent ``_phase_train_one_target`` re-exports the names at its bottom so
historical ``from ._phase_train_one_target import _choose_ensemble_flavour``
imports keep resolving.
"""
from __future__ import annotations

import logging

import numpy as np

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.training.core._phase_train_one_target")


# Per-(split, metric, direction) candidates probed in order to rank ensemble flavours. ``oof.*`` is the only honest
# selection surface (cross_val_predict held-out signal, never used for ES); ``val.*`` is the back-compat fallback for
# single-fold suites that did not stamp OOF; ``test.*`` is the last resort (selecting on it biases downstream test
# metrics optimistic -- emits a one-time WARN).
#
# The list is TASK-AWARE because the report path stamps DIFFERENT metric keys per task: classification ensembles carry
# ``ice`` / ``roc_auc`` / ``pr_auc`` / ``brier_loss`` (nested under class 1 for binary), regression carries ``RMSE`` /
# ``MAE`` / ``R2`` -- and NEITHER stamps the legacy ``integral_error`` key. Probing only ``integral_error`` / ``rmse``
# silently matched nothing on a classification run and fell through to the deterministic first-flavour ('arithm')
# fallback every time, ignoring the genuinely best-calibrated flavour. Within each split the calibration metric is
# tried first (most decision-relevant), then ranking AUC, then the regression losses; the first family any candidate
# exposes wins, so a single list serves both tasks without a task flag. ``integral_error`` / lowercase ``rmse`` are
# retained for back-compat with callers / fixtures that stamp those exact keys (``_read_ensemble_metric`` matches keys
# case-insensitively so production ``RMSE`` resolves the ``rmse`` candidate).
# roc_auc is probed FIRST: bench_ensemble_chooser_rank_metric shows ranking flavours by OOF discrimination beats
# calibration-first on honest held-out test ROC-AUC in 21/21 synthetic cells (mean +0.0024, up to +0.010 low-signal).
# ICE-first picked median/harm (well-calibrated, weaker-discriminating); AUC-first picks arithm. Calibration keys
# (ice/brier) retained AFTER as tie-breakers; per-flavour post-hoc calibration handles the calibration axis separately.
_CLASSIFICATION_METRICS = (
    ("roc_auc", "higher"),
    ("pr_auc", "higher"),
    ("ice", "lower"),
    ("integral_error", "lower"),
    ("brier_loss", "lower"),
    ("log_loss", "lower"),
)
_REGRESSION_METRICS = (
    ("rmse", "lower"),
    ("mae", "lower"),
    ("r2", "higher"),
)


def _build_rank_candidates():
    """Expand (split x metric-family) into the flat probe order: oof first, then val, then test."""
    _metrics = _CLASSIFICATION_METRICS + _REGRESSION_METRICS
    return tuple((split, metric, direction) for split in ("oof", "val", "test") for metric, direction in _metrics)


_ENSEMBLE_RANK_METRIC_CANDIDATES = _build_rank_candidates()


# CONSIDERED AND REJECTED: excluding the rank-fusion flavours (rank_average, rrf -- see ``RANK_FUSION_METHODS``)
# from the probability-metric probes. A rank blend's output is a normalised rank with a uniform marginal, so its
# Brier / log-loss / ICE are not the same quantity a probabilistic blend's are: a production run showed rank_average
# at test Brier 23.14% against 20.75% for every other flavour, which reads as "worse calibrated" when the values
# simply mean something else. Excluding it there would nonetheless REMOVE a candidate the caller explicitly asked
# for, and a rank blend that genuinely wins is a real result worth keeping -- a chooser that quietly narrows its own
# field is worse than one that ranks on an imperfect scale. The probe order makes it near-moot in practice: roc_auc
# is tried FIRST and is rank-invariant, so a calibration key only ever decides a run where no candidate exposes an
# AUC at all. Status quo stands -- every flavour competes on every metric, and a rank blend chosen on a calibration
# metric is an accepted, documented outcome rather than a bug.


def _read_ensemble_metric(ens_result, split: str, metric: str):
    """Read ``ens_result.metrics[split][metric]`` (or nested int-keyed dict 1) returning float or None.

    The metric layout produced by ``train_and_evaluate_model`` is ``model.metrics[split]`` where the value is either a
    flat dict (regression) or a ``{1: {...}}`` class-indexed nested dict (binary / multiclass classification). For
    classifier metrics nested under class 1 the read drills one level; otherwise the flat lookup wins. The lookup is
    case-insensitive so the production regression key ``RMSE`` resolves the lowercase ``rmse`` candidate. Any access /
    type error returns ``None`` so the chooser silently skips the flavour.
    """
    try:
        # ``score_ensemble``'s values are the raw ``train_and_evaluate_model`` return -- a 4-tuple of
        # ``(entry_namespace, train_df, val_df, test_df)`` -- not a bare namespace. A tuple has no
        # ``.metrics``, so every probe returned None and the chooser fell back to the first-emitted
        # flavour on a run whose metrics were all present and printed. The sibling model-list builder
        # already documents and performs this unwrap; doing it here too means any caller handing over
        # score_ensemble's output verbatim gets a metric-driven winner rather than an arbitrary one.
        if isinstance(ens_result, tuple) and ens_result:
            ens_result = ens_result[0]
        _m = getattr(ens_result, "metrics", None)
        if not isinstance(_m, dict):
            return None
        _split = _m.get(split)
        if not isinstance(_split, dict):
            return None
        _val = _lookup_metric_ci(_split, metric)
        if _val is None and 1 in _split and isinstance(_split[1], dict):
            _val = _lookup_metric_ci(_split[1], metric)
        if _val is None:
            return None
        _f = float(_val)
        if not np.isfinite(_f):
            return None
        return _f
    except Exception:
        logger.warning("failed reading metric %r from %r split of ensemble result; skipping flavour", metric, split, exc_info=True)
        return None


def _lookup_metric_ci(_d: dict, metric: str):
    """Return ``_d[metric]`` with an exact-key fast path then a case-insensitive fallback (production ``RMSE`` vs candidate ``rmse``)."""
    _v = _d.get(metric)
    if _v is not None:
        return _v
    _lower = metric.lower()
    for _k, _kv in _d.items():
        if isinstance(_k, str) and _k.lower() == _lower:
            return _kv
    return None


def _choose_ensemble_flavour(ensembles_dict: dict) -> str | None:
    """Winning ensemble flavour key; see :func:`_choose_ensemble_flavour_and_surface` for the rule and the selection surface."""
    return _choose_ensemble_flavour_and_surface(ensembles_dict)[0]


def _choose_ensemble_flavour_and_surface(ensembles_dict: dict, rank_metric_candidates: tuple | None = None) -> tuple[str | None, str | None]:
    """Pick the winning ensemble flavour key and report the split it was chosen on (``oof`` / ``val`` / ``test``, ``None`` for the no-metric fallback).

    The selection surface is what makes the pick honest or optimistic: ``oof`` is held out, ``val`` is the early-stopping surface of every
    member, ``test`` is the holdout itself.

    ``rank_metric_candidates`` overrides the probe order (a tuple of ``(split, metric, direction)``) so a benchmark can compare probe policies through THIS function
    instead of a re-implementation of it (18-F20); ``None`` keeps ``_ENSEMBLE_RANK_METRIC_CANDIDATES``.

    Pick the winning ensemble flavour key from ``score_ensemble``'s return dict.

    ``score_ensemble`` returns ``{flavour_name: ens_result}`` for every candidate it evaluated; the
    suite has no native "winner" concept so we rank by the first metric family any candidate exposes,
    in the task-aware ``_ENSEMBLE_RANK_METRIC_CANDIDATES`` probe order (classification calibration /
    AUC keys then regression losses, each across oof -> val -> test), respecting per-metric direction
    (AUC / R2 higher-is-better, the rest lower-is-better). ``" conf"``-suffixed entries (confident-
    subset variants of each flavour) are skipped here -- they reuse the parent flavour's preds on a
    different subset and aren't independent candidates. ``_diversity`` is a side-channel report stamped
    by ``score_ensemble`` rather than an ensemble; skip it too.

    Return values:
      - ``None`` only when ``ensembles_dict`` is empty / not-a-dict / contains zero non-skip candidates.
      - First-emitted flavour name (deterministic via ``ensembling_methods`` insertion order) when at
        least one candidate exists but NONE expose any of the canonical ranking metrics. A WARN log
        line is emitted in this fallback path so an operator grepping the suite log for
        ``no candidate exposed`` can distinguish a fallback win from a metric-driven win.
      - Otherwise the flavour name whose ranking metric scored best per
        ``_ENSEMBLE_RANK_METRIC_CANDIDATES``.
    """
    if not isinstance(ensembles_dict, dict) or not ensembles_dict:
        return None, None
    _candidates = {k: v for k, v in ensembles_dict.items() if isinstance(k, str) and not k.endswith(" conf") and not k.startswith("_")}
    if not _candidates:
        return None, None
    _probe_order = _ENSEMBLE_RANK_METRIC_CANDIDATES if rank_metric_candidates is None else rank_metric_candidates
    # Pass 1 ranks only on a metric EVERY candidate exposes (a fair competition). Pass 2 (only when no probe covers all candidates) accepts a partial
    # probe but names the flavours it excluded, so a missing metric never silently drops a flavour out of the race (audit 47-F5).
    for _require_full in (True, False):
        for _split, _metric, _direction in _probe_order:
            _scored = [(k, _read_ensemble_metric(v, _split, _metric)) for k, v in _candidates.items()]
            _scored = [(k, s) for k, s in _scored if s is not None]
            if not _scored:
                continue
            if _require_full and len(_scored) < len(_candidates):
                continue
            if not _require_full:
                _excluded = sorted(set(_candidates) - {k for k, _ in _scored})
                log_throttle(
                    logger,
                    "ensemble_chooser_partial_metric_coverage",
                    logging.WARNING,
                    "[_choose_ensemble_flavour] no ranking metric is exposed by every candidate; ranking on %s.%s excludes flavour(s) %s.",
                    _split, _metric, _excluded,
                )
            if _direction == "lower":
                _scored.sort(key=lambda kv: (kv[1], kv[0]))
            else:
                _scored.sort(key=lambda kv: (-kv[1], kv[0]))
            # The module-top comment promises a "one-time WARN at first use" of the test.* fallback because using the honest test split for model selection biases every subsequent test-set metric optimistic. Surface that WARN so production runs reaching this branch are visible in the suite log.
            if _split == "val":
                # Val is the surface every member early-stopped on, so picking the winning flavour there is picking on a
                # biased number; it is also the DEFAULT path, because OOF is only stamped when oof_n_splits >= 2 (off by
                # default). compare_ensembles warns in exactly this situation - so does the suite now.
                log_throttle(
                    logger,
                    "ensemble_chooser_val_split_fallback",
                    logging.WARNING,
                    "[_choose_ensemble_flavour] resolved winner %r via val.%s: no OOF metrics were stamped, and val is the "
                    "early-stopping surface of every member, so the pick is optimistic. Set oof_n_splits>=2 (or a "
                    "calib_size>0 calibration slice) for an honest selection surface.",
                    _scored[0][0], _metric,
                )
            if _split == "test":
                log_throttle(
                    logger,
                    "ensemble_chooser_test_split_fallback",
                    logging.WARNING,
                    "[_choose_ensemble_flavour] resolved winner %r via test.%s (oof.* and val.* "
                    "metrics absent). Using test for selection converts it into a model-selection "
                    "surface and biases downstream test-set metrics; stamp OOF on every candidate "
                    "in production callers.",
                    _scored[0][0], _metric,
                )
            return _scored[0][0], _split
    _fallback = next(iter(_candidates.keys()))
    _probed_metrics = sorted({m for _, m, _ in _probe_order})
    logger.warning(
        "[_choose_ensemble_flavour] no candidate exposed any canonical ranking metric (probed %s across "
        "oof/val/test); falling back to first-emitted flavour %r (deterministic via dict-insertion / "
        "ensembling_methods order).",
        _probed_metrics, _fallback,
    )
    return _fallback, None


def stamp_ensemble_choice(metadata: dict, target_type: object, target_name: str, chosen: str, surface: str | None) -> None:
    """Record the winning flavour under ``ensembles_chosen["simple"]`` and the split it was picked on under ``ensembles_chosen_surface["simple"]``.

    ``surface`` is ``oof`` / ``val`` / ``test``, or ``fallback_first_flavour`` when no candidate exposed a ranking metric.
    """
    metadata.setdefault("ensembles_chosen_surface", {}).setdefault("simple", {}).setdefault(target_type, {})[target_name] = "fallback_first_flavour" if surface is None else surface
    metadata.setdefault("ensembles_chosen", {}).setdefault("simple", {}).setdefault(target_type, {})[target_name] = chosen
