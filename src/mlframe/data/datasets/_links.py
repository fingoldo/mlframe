"""From columns to the latent score that drives the target: additive terms, interactions, gates.

The link is where a scenario states what kind of dependence it is testing, and the kinds are genuinely
different problems rather than degrees of one:

* ``linear`` and ``logistic`` -- every operand is visible marginally, which is the easy case every method
  handles and the one where a benchmark learns nothing.
* ``parity`` -- the operands have ZERO marginal mutual information with the target by construction and only
  become informative jointly, so any marginally greedy ranking is blind to them. This is the case that
  separates methods, and it is the case a multiplicative "interaction" does NOT produce: ``x * y`` leaves
  both operands marginally informative, which is how two builders in this repository ended up named after
  parity while testing nothing of the sort.
* ``threshold`` and the regional gate -- an effect that exists on part of the input space and nowhere else.
  A global summary statistic averages it away, which is a failure mode invisible in every global metric.

Heteroscedasticity lives here rather than in the noise layer on purpose. Making the noise scale depend on a
feature changes how much of the target that feature explains WHERE, so it belongs with the structure that
decides the score, not with the corruption applied to labels afterwards. The features driving the variance
are recorded, because a column that only affects the variance is informative in a way that a mean-based
importance measure cannot see -- a real failure mode, and one this generator can state as truth.
"""

from __future__ import annotations

from typing import cast
import logging
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from mlframe.data.datasets.spec import BasisTerm, GateSpec, LinkSpec, Prior, resolve_knob

logger = logging.getLogger(__name__)

__all__ = ["gate_mask", "parity_term", "tail_gate_term", "additive_score", "basis_term_value", "basis_score", "interaction_score", "link_score", "apply_heteroscedasticity"]


def gate_mask(gate: GateSpec, columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return the boolean mask of rows inside a gate's region.

    A gate is stated either as an explicit interval or as a fraction of the column's own distribution; the
    fraction form is what keeps a region the same SIZE across marginal families, so a regional effect on a
    lognormal column covers the same share of rows as on a normal one.

    Args:
        gate: The region declaration.
        columns: Realised columns, which must contain ``gate.column``.

    Returns:
        A boolean array, one entry per row.

    Raises:
        KeyError: If the gate names a column the dataset does not have.
    """
    if gate.column not in columns:
        raise KeyError(f"gate references column {gate.column!r}, which the dataset does not contain")
    values = columns[gate.column]
    if gate.fraction is not None:
        threshold = float(np.quantile(values, 1.0 - float(gate.fraction)))
        return values >= threshold
    low = -np.inf if gate.low is None else float(gate.low)
    high = np.inf if gate.high is None else float(gate.high)
    return (values >= low) & (values <= high)


def parity_term(operands: Sequence[np.ndarray]) -> np.ndarray:
    """Return the parity of the operands' signs, as ``-1``/``+1``.

    Every operand is marginally independent of the result when the operands are symmetric around zero: the
    parity flips with equal probability whichever side of zero a single operand falls on. That is the whole
    point, and it is what a product term fails to deliver.
    """
    bits = np.ones(operands[0].shape[0], dtype=np.float64)
    for values in operands:
        bits = bits * np.where(values > 0.0, 1.0, -1.0)
    return bits


def additive_score(coefficients: Mapping[str, float], columns: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    """Return the weighted sum of the named columns.

    Args:
        coefficients: Weight per column name.
        columns: Column arrays keyed by name.
        n: Number of rows of the result.

    Returns:
        Float array of length ``n`` holding the weighted sum.

    Raises:
        KeyError: If a coefficient names a column that does not exist, which is a scenario typo that would
            otherwise silently drop a term and change what the scenario tests.
    """
    score = np.zeros(n, dtype=np.float64)
    for name, weight in coefficients.items():
        if name not in columns:
            raise KeyError(f"link coefficient references unknown column {name!r}")
        score = score + float(weight) * columns[name]
    return score


def tail_gate_term(operands: Sequence[np.ndarray], quantile: float, direction: str = "both") -> np.ndarray:
    """Return 1 where every operand sits in the SAME tail, else 0; ``direction`` picks which tails count.

    Symmetric on purpose, and the first version of this was not. Firing only on the joint UPPER tail makes
    each operand marginally informative: being high is necessary for the gate, so a column's own upper decile
    carries a much elevated rate and a plain correlation finds it immediately (measured: +0.51). That bed
    claimed to isolate joint-tail structure and instead handed every univariate filter a strong marginal
    signal.

    Requiring both tails cancels the marginal effect by construction -- being extreme in either direction is
    equally uninformative on its own (measured: +0.01) -- so what remains is genuinely joint. It does NOT
    make the columns invisible to a binned estimator: with ten equal-mass bins a column still carries about a
    third of the gate's own mutual information, because the extreme bins are enriched even after the
    directions cancel. Attenuated, not blind, and the bed is described that way.
    """
    if direction not in ("both", "lower", "upper"):
        raise ValueError(f"unsupported tail gate direction {direction!r}; expected 'both', 'lower' or 'upper'")
    # Only the masks the direction needs are built; the unused quantile pass was pure cost (04-F29).
    want_upper = direction in ("upper", "both")
    want_lower = direction in ("lower", "both")
    upper = np.ones(operands[0].shape[0], dtype=bool)
    lower = np.ones(operands[0].shape[0], dtype=bool)
    for values in operands:
        if want_upper:
            upper &= values >= float(np.quantile(values, quantile))
        if want_lower:
            lower &= values <= float(np.quantile(values, 1.0 - quantile))
    if direction == "upper":
        fires: np.ndarray = upper.astype(np.float64)
    elif direction == "lower":
        fires = lower.astype(np.float64)
    else:
        fires = (upper | lower).astype(np.float64)
    return fires


_FRIEDMAN_KINDS = ("friedman_impedance", "friedman_phase")


def _friedman_term_value(kind: str, operands: Sequence[np.ndarray], weight: float) -> np.ndarray:
    """Return Friedman's second (``friedman_impedance``) or third (``friedman_phase``) function over (x0, x1, x2, x3).

    With ``inner = x1*x2 - 1/(x1*x3)``: impedance is ``sqrt(x0^2 + inner^2)`` and phase is ``atan(inner / x0)`` (``arctan2`` so a
    zero ``x0`` stays finite; identical to the published form while ``x0 > 0``). ``x1`` and ``x3`` must be nonzero, as in the design.
    """
    x0, x1, x2, x3 = operands
    inner = x1 * x2 - 1.0 / (x1 * x3)
    if kind == "friedman_impedance":
        return np.asarray(weight * np.sqrt(np.square(x0) + np.square(inner)), dtype=np.float64)
    return np.asarray(weight * np.arctan2(inner, x0), dtype=np.float64)


def basis_term_value(term: "BasisTerm", columns: Mapping[str, np.ndarray], rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Return one named nonlinear term's contribution, already weighted.

    Args:
        term: The declared term.
        columns: Realised columns, which must contain every column the term names.
        rng: Stream for the one kind that needs a draw, ``group_effect``. Required for it, because a
            per-level effect drawn from an unnamed generator would differ between two runs of the same
            spec and the bed would stop being reproducible.

    Returns:
        The weighted values, one per row.

    Raises:
        KeyError: If the term names a column the dataset does not have.
        ValueError: If the kind is not one this function implements, which means a spec was extended and
            this dispatch was not -- a silent zero term would leave the bed looking like its own control;
            or if ``group_effect`` is asked for without a stream to draw from.
    """
    operands = []
    for name in term.columns:
        if name not in columns:
            raise KeyError(f"basis term {term.kind!r} references unknown column {name!r}")
        operands.append(np.asarray(columns[name], dtype=np.float64))

    weight = float(term.weight)
    if term.kind == "identity":
        return weight * operands[0]
    if term.kind == "centered_square":
        center = float(term.params.get("center", 0.0))
        return cast("np.ndarray", weight * np.square(operands[0] - center))
    if term.kind == "abs_deviation":
        center = float(term.params.get("center", 0.0))
        return cast("np.ndarray", weight * np.abs(operands[0] - center))
    if term.kind == "sin_product":
        frequency = float(term.params.get("frequency", np.pi))
        product = operands[0].copy()
        for values in operands[1:]:
            product = product * values
        return np.asarray(weight * np.sin(frequency * product), dtype=np.float64)
    if term.kind == "group_effect":
        if rng is None:
            raise ValueError("a 'group_effect' term needs a stream: an unnamed draw would make the bed differ between runs of one spec")
        levels, inverse = np.unique(operands[0], return_inverse=True)
        effects = np.asarray(rng.normal(0.0, 1.0, int(levels.shape[0])), dtype=np.float64)
        return np.asarray(weight * effects[np.asarray(inverse, dtype=np.intp)], dtype=np.float64)
    if term.kind == "log_abs_sin":
        # The published compound log|c| * sin(d). The epsilon matches the reference formula, so a value at c = 0 is finite.
        return np.asarray(weight * np.log(np.abs(operands[0]) + 1e-9) * np.sin(operands[1]), dtype=np.float64)
    if term.kind in _FRIEDMAN_KINDS:
        return _friedman_term_value(term.kind, operands, weight)
    if term.kind == "ratio":
        # Floored rather than clipped to a tiny epsilon: a denominator near zero otherwise produces one
        # enormous row that sets the scale of the whole score, and the bed then measures outlier handling
        # instead of the ratio structure it claims to test.
        floor = float(term.params.get("floor", 0.1))
        denominator = np.where(np.abs(operands[1]) < floor, np.sign(operands[1]) * floor + (operands[1] == 0.0) * floor, operands[1])
        # A numerator power turns the ratio into the published a**2 / b without a separate kind; the default of 1.0 is the
        # identity, so no existing bed's values move.
        power = float(term.params.get("power", 1.0))
        numerator = operands[0] if power == 1.0 else np.power(operands[0], power)
        return np.asarray(weight * (numerator / denominator), dtype=np.float64)
    raise ValueError(f"unsupported basis term kind {term.kind!r}")


def basis_score(terms: Sequence["BasisTerm"], columns: Mapping[str, np.ndarray], n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Return the summed contribution of every declared nonlinear term."""
    score = np.zeros(n, dtype=np.float64)
    for term in terms:
        score = score + basis_term_value(term, columns, rng)
    return score


def interaction_score(
    kind: str,
    interactions: Sequence[Sequence[str]],
    weights: Sequence[float],
    columns: Mapping[str, np.ndarray],
    n: int,
    tail_quantile: float = 0.9,
    tail_direction: str = "both",
) -> np.ndarray:
    """Return the contribution of the interaction terms under one link kind.

    Under ``parity`` the term is the sign parity of its operands; under ``tail_gate`` it fires only where
    every operand is in the same tail (with the default ``tail_direction="both"``: all upper or all lower; see :func:`tail_gate_term`); under every other kind it is their product. The distinctions are
    deliberate and are the difference between a bed that tests synergy blindness, one that tests tail
    blindness, and one that only looks like it does either.
    """
    score = np.zeros(n, dtype=np.float64)
    effective = list(weights) if weights else [1.0] * len(interactions)
    for term, weight in zip(interactions, effective):
        operands = []
        for name in term:
            if name not in columns:
                raise KeyError(f"interaction term references unknown column {name!r}")
            operands.append(columns[name])
        if kind == "parity":
            contribution = parity_term(operands)
        elif kind == "tail_gate":
            contribution = tail_gate_term(operands, tail_quantile, tail_direction)
        else:
            contribution = np.prod(np.vstack(operands), axis=0)
        score = score + float(weight) * contribution
    return score


def link_score(
    link: LinkSpec,
    columns: Mapping[str, np.ndarray],
    n: int,
    knob_rng: Optional[np.random.Generator] = None,
    scale_override: Optional[float] = None,
) -> np.ndarray:
    """Return the latent score, before any target-specific transformation.

    ``scale_override`` exists for the ceiling calibration, which bisects on the scale: the calibrator needs
    to evaluate the same score at many scales without rebuilding the spec, and rebuilding it would redraw
    the data and make the bisection non-monotone for a reason unrelated to difficulty.

    Args:
        link: The link declaration.
        columns: Realised columns.
        n: Number of rows.
        knob_rng: Stream for resolving a prior-valued scale.
        scale_override: Scale to use instead of the declared one.

    Returns:
        The score array.
    """
    score = additive_score(link.coefficients, columns, n)
    if link.basis_terms:
        score = score + basis_score(link.basis_terms, columns, n, knob_rng)
    if link.interactions:
        score = score + interaction_score(link.kind, link.interactions, link.interaction_weights, columns, n, tail_quantile=link.tail_quantile, tail_direction=link.tail_direction)
    if link.kind == "polynomial":
        score = score + np.square(score) * 0.25
    # A threshold link needs no transform here: sign(score) * |score| is the score itself, so the law comes from the probability step below (audit 04-F17).

    if link.region is not None:
        # A regional effect is present inside its region and absent outside it, rather than merely weaker:
        # a scaled-down global effect is still visible to a global statistic, which is the failure mode
        # this construction exists to avoid.
        score = np.where(gate_mask(link.region, columns), score, 0.0)

    if scale_override is not None:
        return float(link.intercept) + float(scale_override) * score
    # A prior-valued scale needs a stream; an absent one is a caller error rather than something to
    # paper over with an arbitrary seed, because two runs would then differ for a reason no spec records.
    if isinstance(link.scale, Prior) and knob_rng is None:
        raise ValueError("link.scale is a Prior, so link_score needs a knob_rng to draw it from")
    scale = resolve_knob(link.scale, knob_rng if knob_rng is not None else np.random.default_rng(0))
    return float(link.intercept) + scale * score


def apply_heteroscedasticity(
    score: np.ndarray,
    variance_drivers: Mapping[str, float],
    columns: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    base_sd: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Attenuate the score by a noise scale that depends on the named columns, and report which columns drove it.

    The noise is integrated out rather than drawn: the returned score is the one whose sigmoid equals the
    marginal probability ``E[sigmoid(score + sd * eps)]`` (probit approximation), so ``true_prob`` and the
    Bayes ceilings are attainable from the columns.

    The noise standard deviation is ``base_sd * exp(sum_j w_j * x_j / 2)``, i.e. log-linear in the drivers,
    which keeps it positive without a clip and makes the effect multiplicative in the natural way.

    A column appearing here and nowhere else in the link is informative about the target's UNCERTAINTY and
    not about its mean. Every mean-based importance measure -- correlation, a tree's split gain on the
    mean, a linear coefficient -- is blind to it, and calling it a noise column would be false. The drivers
    are returned so the truth record can say what they are.

    Args:
        score: The latent score to perturb.
        variance_drivers: ``{column: weight}`` controlling the log standard deviation.
        columns: Realised columns.
        rng: Noise stream.
        base_sd: Standard deviation when every driver sits at zero.

    Returns:
        ``(perturbed_score, drivers_used)``.
    """
    if not variance_drivers:
        return score, {}
    log_sd = np.zeros(score.shape[0], dtype=np.float64)
    used: Dict[str, float] = {}
    for name, weight in variance_drivers.items():
        if name not in columns:
            raise KeyError(f"variance driver references unknown column {name!r}")
        log_sd = log_sd + 0.5 * float(weight) * columns[name]
        used[name] = float(weight)
    sd = float(base_sd) * np.exp(np.clip(log_sd, -8.0, 8.0))
    # The per-row noise is integrated OUT (logistic-normal / probit approximation): E_eps[sigmoid(s + sd*eps)] ~= sigmoid(s / sqrt(1 + pi*sd^2/8)).
    # A realised draw is not a function of the columns, so a ceiling computed from it is unattainable by any arm (audit 02-F8). ``rng`` is kept for
    # signature compatibility and is no longer consumed.
    del rng
    return np.asarray(score / np.sqrt(1.0 + (np.pi / 8.0) * sd**2), dtype=np.float64), used
