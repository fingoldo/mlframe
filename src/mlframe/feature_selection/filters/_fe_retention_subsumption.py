"""Engineered-vs-engineered subsumption guard for retention-re-attached pure forms.

The usability-aware pure-form retention pass (``_fe_pure_form_retention``) re-attaches a PURE single-pair engineered form (``mul(log(c),sin(d))``,
``div(sqr(a),sin(b))``) AFTER the post-FE engineered-vs-engineered CMI redundancy gate (``_fe_cmi_redundancy_gate``) has already run. The gate therefore never
gets to test those re-attached forms against the engineered survivors that were admitted BEFORE retention. When one of those incumbents is a FUSED compound that
already carries BOTH additive halves of the target - e.g. the canonical ``add(neg(mul(sqr(a),reciproc(b))),neg(mul(log(c),sin(d))))`` for ``y = a**2/b +
log(c)*sin(d)`` -- a re-attached pure half is fully REDUNDANT: given the full compound it carries ~0 additional information about ``y`` (and a linear model
reads the additive term straight off the compound). The result is the fragmentation regression: one full compound PLUS several pure sub-fragments.

This module supplies the engineered analog of the existing post-retention RAW redundancy drop (``_fe_raw_redundancy_drop``): before a retention candidate is
committed, condition it on the already-admitted engineered survivors and DROP it when its information collapses given them. The decision reuses the SAME
n-invariant debiased-excess-CMI machinery the S5 gate validated - a retention form is subsumed iff its conditional CMI given the incumbent survivors fails the
within-stratum permutation floor OR its debiased conditional excess retains less than ``RETAIN_FRAC`` of its OWN marginal debiased excess. A genuinely
COMPLEMENTARY pure form (one the incumbents do NOT already span - the case the retention pass exists to rescue) keeps a large residual and is admitted; only a
sub-fragment of an incumbent compound is dropped.

Pure (no live framework state captured) so a fitted MRMR stays picklable.


Backends and memory (2026-11-16): the guard scores one re-attached form at a time against the admitted engineered survivors (a column block of the incumbents plus the candidate), by the CMI redundancy gate
(``_fe_cmi_redundancy_gate``: device partition counting, the device or the host contingency-table null, the host-versus-device choice of ``cmi_perm_null_backend``). It adds no kernel of its own;
``audits/2026-10-22/profiles/_fe_retention_subsumption.md`` has the measured figures."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from mlframe._finite import all_finite
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

# Scale-free retention fraction (TAU), shared default with the S5 engineered gate and the raw redundancy drop. A retention candidate must retain >= this fraction
# of its OWN marginal debiased excess as CONDITIONAL excess (given the incumbent engineered survivors) to count as carrying genuinely complementary information. A
# pure sub-fragment of a fused incumbent compound collapses to ~0; a genuinely complementary pure form keeps the bulk of its marginal.
RETAIN_FRAC = 0.15

_BINS = 10
_MIN_ROWS = 500


def _is_device(x) -> bool:
    """Whether ``x`` is a cupy array (the strict-resident caller hands the replayed columns over without copying them to the host)."""
    return type(x).__module__.split(".", 1)[0] == "cupy"


def _flat(x):
    """1-D double view of a host or device column."""
    return x.astype(_crit_np_dtype(), copy=False).ravel() if _is_device(x) else np.asarray(x, dtype=_crit_np_dtype()).ravel()


def _clean(x):
    """Non-finite values -> 0, on whichever side ``x`` lives."""
    if _is_device(x):
        import cupy as cp

        return cp.where(cp.isfinite(x), x, cp.asarray(0.0, dtype=x.dtype))
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _all_finite(x) -> bool:
    """Whether every value is finite (a scalar read for a device column)."""
    if _is_device(x):
        import cupy as cp

        return bool(cp.isfinite(x).all())
    return bool(all_finite(x))


def replay_candidate_continuous(recipe: Any, X: Any, apply_fn: Any) -> Any:
    """Continuous values of a retention candidate's recipe replayed on ``X``: a scrubbed DEVICE column when the strict-resident path can replay it there
    (a ``unary_binary`` recipe), so the subsumption check scores it without copying it to the host; else the host replay through ``apply_fn``."""
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        if fe_gpu_strict_resident_enabled() and getattr(recipe, "kind", None) == "unary_binary":
            from .engineered_recipes import apply_unary_binary_gpu_resident

            dev = apply_unary_binary_gpu_resident(recipe, X)
            if dev is not None:
                return dev.ravel()
    except Exception as e:
        log_throttle(logger, "_fe_retention_subsumption.device_replay", logging.WARNING, "device replay of the retention candidate failed, using the host replay: %s", e)
    host = _to_host(apply_fn(recipe, X)).ravel()  # a replay that yields a card column is read back here (np.asarray cannot take a cupy array)
    return np.nan_to_num(host, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def replay_candidate_host(recipe: Any, X: Any, apply_fn: Any) -> np.ndarray:
    """:func:`replay_candidate_continuous` on the host: a host copy this fit already made of the replay (the replay memo of ``apply_recipe``) is reused, else the
    column is replayed (on the device where the strict path can) and read back once, that copy recorded for the next reader of the same column."""
    from .engineered_recipes import record_replayed_host_values, replayed_host_values

    hit = replayed_host_values(recipe, X)
    if hit is not None:
        cached: np.ndarray = np.nan_to_num(hit.ravel(), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return cached
    values = replay_candidate_continuous(recipe, X, apply_fn)
    if not _is_device(values):
        return cast(np.ndarray, values)
    import cupy as cp

    host = np.asarray(cp.asnumpy(values))
    record_replayed_host_values(recipe, X, host)
    return host


def _to_host(x) -> np.ndarray:
    """Host copy of a column that is only needed on the host fallback path."""
    if _is_device(x):
        import cupy as cp

        return np.asarray(cp.asnumpy(x), dtype=_crit_np_dtype())
    return cast(np.ndarray, x)


def _power_ceiling_from_joint(joint: np.ndarray, null_mean: float) -> float:
    """``H(y | z) - null_mean`` from the ``(z-cell, y-class)`` count matrix ``joint``: the largest debiased conditional MI any candidate can show."""
    n = float(joint.sum())
    nz = joint > 0
    h_joint = -float(np.sum(joint[nz] / n * np.log(joint[nz] / n)))
    cnt_z = joint.sum(axis=1)
    nzz = cnt_z > 0
    h_z = -float(np.sum(cnt_z[nzz] / n * np.log(cnt_z[nzz] / n)))
    return max(0.0, h_joint - h_z - float(null_mean))


def _max_conditional_excess(z: np.ndarray, y: np.ndarray, null_mean: float) -> float:
    """Largest debiased conditional MI any candidate can show given the support ``z``: ``H(y | z)`` in nats minus the null bias ``null_mean``."""
    zi = np.unique(z, return_inverse=True)[1].astype(np.int64)
    yi = np.unique(y, return_inverse=True)[1].astype(np.int64)
    ky = int(yi.max()) + 1
    # Intentional float64: joint counts accumulated in double so large cell counts stay exact
    joint = np.bincount(zi * ky + yi, minlength=(int(zi.max()) + 1) * ky).astype(np.float64).reshape(-1, ky)
    return _power_ceiling_from_joint(joint, null_mean)


def _device_max_conditional_excess(z_dev, zcard: int, y: np.ndarray, null_mean: float) -> float:
    """``_max_conditional_excess`` for a resident support ``z_dev`` of renumbered codes in ``[0, zcard)``: only the small count matrix crosses the bus, never the column."""
    import cupy as cp

    yi = np.unique(y, return_inverse=True)[1].astype(np.int64)
    ky = int(yi.max()) + 1
    # Intentional float64: joint counts accumulated in double so large cell counts stay exact
    joint = cp.bincount(z_dev.astype(cp.int64) * ky + cp.asarray(yi), minlength=int(zcard) * ky).astype(cp.float64).reshape(-1, ky)
    return _power_ceiling_from_joint(cp.asnumpy(joint), null_mean)


_MIN_ROWS_PER_SUPPORT_CELL = 30  # rows per cell of the incumbents' joint support above which the power guard is moot (the stratum floor of the conditional estimators)


def _verdict_is_subsumed(
    cmi: float, floor: float, excess: float, marg_excess: float, retain_frac: float, power_ceiling: float, null_mean: float = 0.0, keep_underpowered: bool = False
) -> bool:
    """The subsumption verdict from the observed conditional MI, its permutation floor and the debiased excesses.

    Power guard: I(cand; y | Z) cannot exceed H(y | Z), and the plug-in estimate carries the null bias ``null_mean``, so the largest excess any
    candidate could show is H(y | Z) - null_mean. When that is below the relative bar the test cannot return "retained" for ANY candidate,
    however informative: with many incumbents the joint support has about one row per cell, H(y | Z) collapses to ~0, and every column is
    declared subsumed, the true signal included. Such a verdict proves nothing, so the candidate is kept.

    ``keep_underpowered`` adds the same guard at the candidate's own effect size: a candidate the incumbents leave untouched keeps about its marginal
    excess, so when that excess does not reach the floor's height above the null mean, the observed information falls under the floor whether the
    candidate is subsumed or not. A weak independent column beside several incumbents (a joint support of a few rows per cell lifts the floor by
    0.006-0.011 nats at 2100 rows, above a 0.0056-nat linear term) was declared subsumed that way.
    """
    bar = float(retain_frac) * max(0.0, marg_excess)
    if power_ceiling < bar:
        logger.debug("retention_form_is_subsumed: the support leaves no power (H(y|Z) - null bias < relative bar); candidate kept")
        return False
    if keep_underpowered and marg_excess <= floor - null_mean:
        logger.debug("retention_form_is_subsumed: the candidate's marginal excess does not reach the floor above the null mean; candidate kept")
        return False
    return not (cmi > floor and excess >= bar)


def _support_power_ceiling(z_support: Any, z_support_dev: Any, zcard: int, y_arr: np.ndarray, null_mean: float, n: int) -> float:
    """The largest conditional excess any candidate could show given the incumbents' joint support (``inf`` when the support is well populated)."""
    if int(n) >= _MIN_ROWS_PER_SUPPORT_CELL * max(1, int(zcard)):
        # a well-populated support: H(y | Z) near zero is then the incumbents' own determinism of y (a XOR composite names the target), not a collapse of sparse cells, so the
        # power guard does not apply and a zero conditional information is a real verdict
        return float("inf")
    # The power guard reads the support only through its (z, y) counts: on the resident path those counts are built on the device.
    if z_support is None:
        return float(_device_max_conditional_excess(z_support_dev, zcard, y_arr, null_mean))
    return float(_max_conditional_excess(z_support, y_arr, null_mean))


def _subsample_retention_rows(cand: np.ndarray, y_arr: np.ndarray, inc: list, n: int) -> tuple:
    """Stride-subsample the candidate, the target and every incumbent together above ``MLFRAME_RETENTION_NULL_MAX_ROWS`` so they stay row-aligned."""
    import os as _os_ss
    _ret_max = int(_os_ss.environ.get("MLFRAME_RETENTION_NULL_MAX_ROWS", "250000"))
    if _ret_max > 0 and n > _ret_max:
        _st = int(n // _ret_max)
        if _st > 1:
            cand = cand[::_st]
            y_arr = np.ascontiguousarray(y_arr[::_st])
            inc = [c[::_st] for c in inc]
            n = int(cand.shape[0])
    return cand, y_arr, inc, n


def retention_form_is_subsumed(
    *,
    cand_continuous: np.ndarray,
    incumbent_continuous: Sequence[np.ndarray],
    y_binned: np.ndarray,
    y_continuous: "np.ndarray | None" = None,
    retain_frac: float = RETAIN_FRAC,
    nbins: int = _BINS,
    seed: int = 0,
    keep_underpowered: bool = False,
) -> bool:
    """True iff the retention candidate carries NO significant information about ``y`` beyond the already-admitted incumbent engineered survivors - i.e. it is a
    redundant sub-fragment that must NOT be re-attached.

    ``keep_underpowered`` keeps a candidate whose own marginal excess could not clear the conditional floor (see ``_verdict_is_subsumed``). A caller
    whose verdict DROPS a selected column sets it; a caller that decides whether to ADD a form leaves it off, so an untestable form stays out.

    ``cand_continuous`` / ``incumbent_continuous`` are full-n continuous engineered columns (binned here with the production quantile binner). With NO incumbent
    survivor the candidate cannot be proven redundant -> returns False (retain). Any estimator failure -> False (the conservative retain direction: never silently
    drop a form the retention pass wanted).

    The verdict is INFORMATION-THEORETIC (two debiased-CMI legs), NOT linear. A linear-usability guard was considered - the retention pass exists to rescue a pure
    form a LINEAR model needs that the MI greedy dropped for a higher-MI nonlinear cross-mix, and a partial-rank-correlation residual could in principle distinguish
    a pure half ADDITIVELY subsumed by a clean compound (``mul(log(c), sin(d))`` given ``add(a**2/b, log(c)*sin(d))`` -> DROP) from one whose only incumbents are
    nonlinear cross-mixes (``div(neg(a),sqrt(b))`` -> KEEP). But it was REJECTED: an admitted fused compound's nuisance second additive term leaks a spurious
    partial-linear residual for the pure half, so the linear leg re-kept exactly the sub-fragments the strengthened ONE-fused-compound contract requires dropping.
    The CMI legs alone get the F2 cross-mix case right anyway - a genuine cross-mix incumbent does NOT collapse the candidate's conditional CMI, so it stays above
    the floor
    + relative bar and is retained. ``y_continuous`` is accepted for API symmetry with the raw-
    redundancy linear leg but is not consulted; the CMI verdict stands."""
    try:
        from ._mi_greedy_cmi_fe import _cmi_from_binned, _quantile_bin, _renumber_joint
        from ._fe_cmi_redundancy_gate import _conditional_perm_null
    except ImportError as e:
        log_throttle(logger, "_fe_retention_subsumption.import", logging.WARNING, "import for the conditional-permutation-null path failed, retaining the candidate: %s", e)
        return False

    inc = [_flat(c) for c in incumbent_continuous if c is not None]
    if not inc:
        return False
    cand = _flat(cand_continuous)
    n = cand.shape[0]
    if n < _MIN_ROWS or any(c.shape[0] != n for c in inc):
        return False
    y_arr = np.ascontiguousarray(np.asarray(y_binned)).ravel()
    if not np.issubdtype(y_arr.dtype, np.integer):
        y_arr = y_arr.astype(np.int64)
    if y_arr.shape[0] != n:
        return False

    # SCORING SUBSAMPLE (2026-07-03). The subsumption verdict is a wide-margin two-CMI-leg DECISION (floor + relative-bar) that is selection-equivalent under a large
    # strided subsample, while binning the candidate + every incumbent, both observed CMIs, AND the two within-stratum permutation nulls on full 1M rows made this one
    # of the top ``_conditional_perm_null`` callers (~2s at 1M). Strided-subsample the candidate, y, and every incumbent TOGETHER (same stride -> aligned rows) above
    # MLFRAME_RETENTION_NULL_MAX_ROWS (default 250k, 0=full-n) so the binning + observed CMI + null all decide on one consistent slice. The verdict is a bool -> no
    # output values to keep full-n.
    cand, y_arr, inc, n = _subsample_retention_rows(cand, y_arr, inc, n)

    try:
        cand = _clean(cand)
        _inc_clean = [_clean(c) for c in inc]
        # DEVICE-BORN candidate + support residency (default ON under strict-resident; opt-out MLFRAME_FE_GATE_RESIDENT_CANDS=0), mirroring the raw-redundancy drop.
        # Device-bin the candidate + each incumbent ONCE (resident int64 codes = same percentile-edge partition as the host _quantile_bin) and join the support ON device,
        # so the candidate codes + Z never re-cross H2D at the cmi_cand_x / cmi_z sites. Host copies (the D2H of the SAME partition) remain the byte-path fallback for
        # _renumber_joint and the CPU sites. Any non-finite / cupy fault falls back to the host quantile binner.
        import os as _os
        _resident = False
        if _os.environ.get("MLFRAME_FE_GATE_RESIDENT_CANDS", "1").strip().lower() in ("1", "true", "on", "yes"):
            try:
                from ._gpu_strict_fe import fe_gpu_strict_resident_enabled
                from ._mi_greedy_cmi_fe import _cmi_gpu_enabled
                _resident = bool(fe_gpu_strict_resident_enabled()) and bool(_cmi_gpu_enabled(n=int(cand.shape[0]), p=1 + len(inc)))
            except Exception as e:
                logger.warning("fe_gpu_strict_resident_enabled/_cmi_gpu_enabled check failed, defaulting to non-resident: %s", e)
                _resident = False
        cand_dev = None
        z_support_dev = None
        if _resident and _all_finite(cand) and all(_all_finite(c) for c in _inc_clean):
            try:
                from ._mi_greedy_cmi_fe import _quantile_bin_gpu_resident, _renumber_joint_gpu
                from ._mi_greedy_cmi_fe_binning import _quantile_bin_device

                def _bin_resident(x):
                    """Resident codes of a host column (content-cached upload) or of a column already on the device."""
                    return _quantile_bin_device(x, int(nbins)) if _is_device(x) else _quantile_bin_gpu_resident(x, int(nbins))

                cand_dev = _bin_resident(cand)
                _inc_dev = [_bin_resident(c) for c in _inc_clean]
                if cand_dev is not None and _inc_dev and all(d is not None for d in _inc_dev):
                    # No host copies: the candidate / incumbent codes and their joint support are scored on the device, and the host forms below are only built on the fallback path.
                    z_support_dev, _zcard = _renumber_joint_gpu(*_inc_dev)
                else:
                    cand_dev = None
            except Exception as e:
                logger.warning("resident candidate/support upload failed, falling back to the host path: %s", e)
                cand_dev = None
                z_support_dev = None
        cand_bin = None
        z_support = None
        if cand_dev is None:
            cand_bin = np.asarray(_quantile_bin(_to_host(cand), nbins=nbins)).astype(np.int64).ravel()
            inc_bins = [np.asarray(_quantile_bin(_to_host(c), nbins=nbins)).astype(np.int64).ravel() for c in _inc_clean]
            z_support, _zcard = _renumber_joint(*inc_bins)  # _renumber_joint returns the occupied cardinality
        # Prefer the resident candidate codes + device-born support for the scoring (resident-input branches); host otherwise.
        _cb = cand_dev if cand_dev is not None else cand_bin
        _zc = z_support_dev if z_support_dev is not None else z_support
        # kx=nbins (candidate is nbins-binned) / kz=_zcard skip the per-call int(dx.max())/int(dz.max()) reads.
        assert _cb is not None, "the candidate codes are resident or host, never both missing"
        _cbkx = int(nbins)
        # Candidate's OWN marginal debiased excess (the reference scale for the relative bar).
        _marg_floor, marg_null_mean = _conditional_perm_null(_cb, y_arr, None, seed=seed)
        marg_cmi = float(_cmi_from_binned(_cb, y_arr, None, kx=_cbkx))
        marg_excess = max(0.0, marg_cmi - marg_null_mean)
        # Conditional CMI given the incumbent engineered survivors.
        cmi = float(_cmi_from_binned(_cb, y_arr, _zc, kx=_cbkx, kz=int(_zcard)))
        floor, null_mean = _conditional_perm_null(_cb, y_arr, z_support, seed=seed, z_support_dev=z_support_dev)
        excess = max(0.0, cmi - null_mean)
        power_ceiling = _support_power_ceiling(z_support, z_support_dev, _zcard, y_arr, null_mean, n)
    except Exception as e:
        logger.warning("retention_form_is_subsumed: CMI/perm-null scoring failed, treating the candidate as NOT subsumed (conservative keep): %s", e)
        return False

    # SUBSUMED iff it neither clears the significance floor NOR retains a meaningful fraction of its marginal given the incumbents. Carrying genuinely new information
    # requires BOTH legs to hold - a redundant sub-fragment of an incumbent compound fails them; a complementary form passes. ``y_continuous`` is accepted for API
    # symmetry with the raw-redundancy linear leg but the verdict is intentionally INFORMATION-theoretic: a pure half whose information is wholly carried by an
    # admitted fused compound is dropped even when a degenerate partial-linear test would (spuriously, via the compound's nuisance second term) read a residual - the
    # strengthened ONE-fused-compound contract.
    return _verdict_is_subsumed(cmi, floor, excess, marg_excess, retain_frac, power_ceiling, null_mean=null_mean, keep_underpowered=keep_underpowered)


__all__ = ["retention_form_is_subsumed", "replay_candidate_continuous", "RETAIN_FRAC"]
