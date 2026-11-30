"""The generator: a pure function from a spec and a seed to data plus the truth that produced it.

``generate(spec)`` is deterministic in the spec alone. Every stream is addressed by name, so inserting a
column into the middle of a spec leaves every other column bit-identical -- the property that makes a
scenario library editable at all, and the one that positional ``SeedSequence.spawn`` quietly destroys.

Order of operations, and why it is this order:

1. exogenous marginals, so heavy tails, point masses and categorical levels exist before anything reads
   them;
2. latents and their reflections, which OVERWRITE columns of the same name -- a spec declaring both is
   saying the column is a reflection;
3. the link score at unit scale, then calibration to the declared ceiling, then prevalence;
4. corruption of ``true_prob``, never of the labels directly;
5. labels drawn once from the final probability.

Steps 3 to 5 are separated for a reason. Calibrating before setting prevalence and corrupting before drawing
labels keeps each stage a function of the previous stage's probabilities, so ``true_prob`` on the returned
truth is exactly the law the labels came from -- not an approximation of it, and not the clean law with a
corruption applied somewhere downstream where nothing records it.

The returned frame is pandas because that is what every consumer in this repository -- the arms, the
protocol layer, the downstream panel -- already takes. Categorical columns carry their declared levels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mlframe.data.datasets._columns import draw_features, standardize
from mlframe.data.datasets._derived import derived_order, realize_derived
from mlframe.data.datasets._latent import realize_latents
from mlframe.data.datasets._links import apply_heteroscedasticity, link_score
from mlframe.data.datasets._targets_nonbinary import rotate_weights
from mlframe.data.datasets._missing import apply_missingness
from mlframe.data.datasets._noise import apply_corruption
from mlframe.data.datasets._rng import stream_for
from mlframe.data.datasets._scm import build_ground_truth, graph_from_spec, link_regions
from mlframe.data.datasets._target import bayes_auc, bayes_brier, calibrate_scale, probability_from_score, sample_labels, shift_to_prevalence
from mlframe.data.datasets.ground_truth import GroundTruth
from mlframe.data.datasets.spec import DatasetSpec, TargetSpec, resolve_knob

logger = logging.getLogger(__name__)

__all__ = ["GeneratedDataset", "generate"]


@dataclass(frozen=True)
class GeneratedDataset:
    """A realised dataset: the frame, the labels, and the truth that generated them."""

    frame: pd.DataFrame
    target: pd.Series
    truth: GroundTruth
    calibration: Dict[str, Any]

    def as_tuple(self) -> Tuple[pd.DataFrame, pd.Series, GroundTruth]:
        """Return ``(frame, target, truth)`` for callers that prefer the positional form."""
        return self.frame, self.target, self.truth


def _assemble_frame(spec: DatasetSpec, columns: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Build the frame in the spec's declared column order, applying declared dtypes.

    The column order is never shuffled. ``sklearn.make_classification`` shuffles, which is precisely how it
    loses the ability to tell a caller which columns were informative; a generator whose entire purpose is
    to retain ground truth must not repeat that.
    """
    data: Dict[str, Any] = {}
    for feature in spec.features:
        values = columns[feature.name]
        # A masked cell arrives here as NaN, and both non-float dtypes need widening to hold it. Never a
        # sentinel: a -999 in an integer column is a value some method will cheerfully treat as a very
        # small number, which silently turns a missingness bed into an outlier bed.
        holes = ~np.isfinite(values)
        if feature.dtype == "category":
            levels = feature.levels or ()
            codes = np.where(holes, -1, np.clip(np.nan_to_num(values, nan=0.0).astype(int), 0, max(len(levels) - 1, 0)))
            data[feature.name] = pd.Categorical.from_codes(codes, categories=list(levels))
        elif feature.dtype == "int":
            rounded = np.rint(np.nan_to_num(values, nan=0.0)).astype(np.int64)
            # Widened ONLY when there are holes: pandas' nullable Int64 is handled worse than plain int64
            # by several downstream estimators, so a bed with no missingness must not pay for one that has it.
            if holes.any():
                widened = pd.array(rounded, dtype="Int64")
                widened[holes] = pd.NA
                data[feature.name] = widened
            else:
                data[feature.name] = rounded
        else:
            data[feature.name] = values.astype(np.float64)
    return pd.DataFrame(data, columns=list(spec.feature_names()))


def _realize_copulas(spec: DatasetSpec, columns: Dict[str, np.ndarray], scales: Dict[str, float]) -> None:
    """Overwrite each declared copula group's columns with jointly dependent draws, in place.

    Runs after the marginal layer and before anything reads the columns: a copula decides the DEPENDENCE
    among a group, and the group's own marginal draws are what it replaces. Margins are re-imposed here
    rather than inherited, because the point of a copula is that dependence and margin are separable and a
    bed that mixes them tests the margin while claiming to test the joint.
    """
    from mlframe.data.datasets._copula import sample_copula

    for group in spec.copulas:
        stream = stream_for(spec.root_seed, spec.name, "copula", ",".join(group.columns))
        knobs = stream_for(spec.root_seed, spec.name, "copula_knobs", ",".join(group.columns))
        uniforms = sample_copula(
            stream,
            int(spec.n_samples),
            len(group.columns),
            family=group.family,
            rho=resolve_knob(group.rho, knobs),
            df=resolve_knob(group.df, knobs),
            theta=resolve_knob(group.theta, knobs),
        )
        for index, name in enumerate(group.columns):
            column = uniforms[:, index]
            if group.margin == "normal":
                from scipy import stats

                # Clipped away from the open interval's ends: an exact 0 or 1 uniform maps to an infinity,
                # and one infinite cell would dominate every scale computed downstream.
                column = np.asarray(stats.norm.ppf(np.clip(column, 1e-9, 1 - 1e-9)), dtype=np.float64)
            scaled, scale = standardize(column)
            columns[name] = scaled
            scales[name] = scale


def _variance_drivers(target: TargetSpec) -> Dict[str, float]:
    """Return the heteroscedasticity drivers a target declares, if any.

    Declared through the link's provenance-free extras rather than a dedicated field so that adding
    heteroscedasticity to a scenario does not change the hash of every spec that does not use it.
    """
    region = target.link.region
    if region is None or region.fraction is None:
        return {}
    # A region declared with a fraction doubles as a variance driver: the effect is present inside it and
    # the uncertainty differs outside, which is the shape most real regional effects actually have.
    return {region.column: 1.0}


def generate(spec: DatasetSpec, target_name: Optional[str] = None) -> GeneratedDataset:
    """Realise one dataset from its specification.

    Args:
        spec: The complete description, including its root seed.
        target_name: Which declared target to realise; defaults to the first.

    Returns:
        A :class:`GeneratedDataset` whose truth carries ``true_prob`` for the law the labels came from, the
        pre-standardisation scale of every column, and the calibration record.

    Raises:
        ValueError: If the spec declares no target, since a dataset without one has nothing to be truth
            about.
    """
    if not spec.targets:
        raise ValueError(f"spec {spec.name!r} declares no target")
    if target_name is None:
        target = spec.targets[0]
    else:
        matches = [t for t in spec.targets if t.name == target_name]
        if not matches:
            raise ValueError(f"spec {spec.name!r} has no target named {target_name!r}; declared: {[t.name for t in spec.targets]}")
        target = matches[0]

    n = int(spec.n_samples)
    columns, scales = draw_features(spec.features, n, spec.root_seed, spec.name)
    # Copula groups replace their members' independent draws before anything else reads them: the group's
    # dependence structure is the declaration, and the marginal layer only supplied placeholders for it.
    _realize_copulas(spec, columns, scales)
    latent_columns, factors, latent_scales, redundancy_groups = realize_latents(spec.latents, n, spec.root_seed, spec.name)
    columns.update(latent_columns)
    scales.update(latent_scales)

    # Edges are data, not documentation: a column with declared parents is REALISED from them. Ancestors of
    # the target are built here, before the link consumes them; descendants are built after the label
    # exists, further down.
    graph = graph_from_spec(spec, target_name=target.name)
    reflected = [name for latent in spec.latents for name in latent.reflections]
    before_target, after_target = derived_order(graph, list(spec.feature_names()), target.name, list(factors), reflected)
    realize_derived(before_target, graph, columns, scales, target.name, {}, spec.root_seed, spec.name, latent_values=factors)

    # Private deltas are addressable by the link but never emitted as columns: they are what makes the
    # reflections jointly necessary, and exposing them would hand the answer to any selector.
    link_inputs: Dict[str, np.ndarray] = dict(columns)
    link_inputs.update(factors)

    knob_rng = stream_for(spec.root_seed, spec.name, "knobs", target.name)
    unit_score = link_score(target.link, link_inputs, n, knob_rng=knob_rng, scale_override=1.0)

    prevalence = resolve_knob(target.prevalence, knob_rng)
    # A prior-valued corruption rate is drawn ONCE: re-resolving it inside ``probability_at`` redrew it on every bisection step (so the calibration, the recorded
    # AUC and the labels came from different laws) and made the number of knob-stream draws depend on how many steps the bisection took.
    resolved_noise = target.noise.model_copy(update={"rate": resolve_knob(target.noise.rate, knob_rng)}) if target.noise.kind != "none" else target.noise
    corruption_rng = stream_for(spec.root_seed, spec.name, "corruption", target.name)
    drivers = _variance_drivers(target)
    used_drivers: Dict[str, float] = {}
    shift_seen = 0.0
    caveat_seen: Optional[str] = None

    def probability_at(candidate_scale: float) -> np.ndarray:
        """Return the final per-row probabilities a candidate link scale produces.

        Everything between the score and the law the labels come from lives inside here -- the
        heteroscedastic term, the prevalence shift and the corruption -- so the calibration bisects on the
        ceiling that actually ships rather than on a clean intermediate nobody ever observes. The
        heteroscedastic noise redraws per call from a fresh stream derived by name, so the bisection sees
        one consistent realisation rather than a moving target.
        """
        nonlocal used_drivers, shift_seen, caveat_seen
        candidate = candidate_scale * unit_score
        if drivers:
            candidate, used_drivers = apply_heteroscedasticity(candidate, drivers, columns, stream_for(spec.root_seed, spec.name, "hetero", target.name))
        shifted, shift_seen = shift_to_prevalence(candidate, float(prevalence), target.link.kind)
        corrupted, caveat_seen = apply_corruption(shifted, resolved_noise, columns, corruption_rng, knob_rng=knob_rng)
        return corrupted

    if target.kind != "binary":
        # A non-binary target has no AUC to bisect on and no prevalence to shift, so it takes its own
        # path: the declared link scale, the kind's own law, and the kind's own exact ceiling. The binary
        # machinery above is not "skipped" here -- it is meaningless for these kinds, and forcing them
        # through it would report a ceiling in a metric the target does not have.
        return _generate_non_binary(spec, target, columns, scales, unit_score, knob_rng, graph, after_target, redundancy_groups, factors)

    if target.calibrate_to is not None and target.calibrate_to.metric == "auc":
        scale, achieved = calibrate_scale(probability_at, float(target.calibrate_to.value))
        calibration: Dict[str, Any] = {"requested": float(target.calibrate_to.value), "achieved_auc": achieved, "scale": scale}
    else:
        scale = resolve_knob(target.link.scale, knob_rng)
        calibration = {"requested": None, "achieved_auc": None, "scale": scale}

    probability = probability_at(scale)
    caveat = caveat_seen
    calibration["intercept_shift"] = shift_seen
    if used_drivers:
        calibration["variance_drivers"] = used_drivers
    labels = sample_labels(probability, stream_for(spec.root_seed, spec.name, "labels", target.name))
    if after_target:
        # A child of the label -- a collider, a downstream measurement -- is realised from the label that
        # actually happened, not from the probability behind it: an observable of this kind never sees the
        # probability, and building it from one would make it cleaner than any real measurement can be.
        realize_derived(after_target, graph, columns, scales, target.name, {target.name: labels}, spec.root_seed, spec.name, latent_values=factors)

    # Masking happens HERE: after the link, after calibration, after the labels. `true_prob` is the law
    # relating COMPLETE values to the target, and that is the law the labels came from; hiding values
    # afterwards changes what a method can see and not what is true. Applying the mask earlier would make
    # the recorded ceiling the ceiling of a half-observed world, which nothing here computes.
    columns, missing_caveats = apply_missingness(spec.missingness, columns, spec.root_seed, spec.name, knob_rng)

    structural = build_ground_truth(spec, target_name=target.name, redundancy_groups=redundancy_groups, regions=link_regions(target.link))
    caveats = list(structural.caveats) + missing_caveats
    if caveat:
        caveats.append(caveat)
    requested, achieved = calibration["requested"], calibration["achieved_auc"]
    # The caveat threshold is the spec's own ceiling tolerance, not a hard-coded 0.01 that ignored it (audit 04-F16).
    _tolerance = float(target.calibrate_to.tolerance) if target.calibrate_to is not None else 0.005
    if requested is not None and achieved is not None and abs(float(achieved) - float(requested)) > _tolerance:
        caveats.append(f"requested ceiling AUC {float(requested):.3f} was not reachable; achieved {float(achieved):.3f}")
    # A latent that drives the target and that no column reflects is part of the Bayes probability but not of anything an
    # arm can observe, so the reported Bayes AUC overstates what the columns can reach. Say so where the number is read.
    link_names = set(target.link.coefficients) | {name for term in target.link.basis_terms for name in term.columns} | {n for group in target.link.interactions for n in group}
    unobserved = sorted(latent.name for latent in spec.latents if not latent.reflections and latent.name in link_names)
    if unobserved:
        caveats.append(f"the Bayes AUC counts the unobserved latent factor(s) {unobserved}, which no column carries; the AUC the columns can reach is lower")
        calibration["bayes_auc_counts_unobserved"] = unobserved
    # Rebuilt rather than mutated: both records are frozen, and reaching past that with object.__setattr__
    # would work today and break the moment either grows a cached derived field.
    truth = replace(
        structural,
        features={name: replace(entry, pre_standardization_scale=scales.get(name)) for name, entry in structural.features.items()},
        true_prob=probability,
        true_mean=probability,
        caveats=tuple(caveats),
    )

    calibration["bayes_auc"] = bayes_auc(probability)
    calibration["bayes_brier"] = bayes_brier(probability)
    calibration["prevalence"] = float(np.mean(probability))

    frame = _assemble_frame(spec, columns)
    return GeneratedDataset(frame=frame, target=pd.Series(labels, name=target.name), truth=truth, calibration=calibration)


def _probability_only(spec: DatasetSpec, target: TargetSpec, columns: Dict[str, np.ndarray], scale: float) -> np.ndarray:
    """Return the probabilities a given scale would produce, for callers exploring a difficulty sweep.

    Kept separate from :func:`generate` so a sweep does not redraw the data at every point: redrawing makes
    the difficulty curve non-monotone for a reason that has nothing to do with difficulty.

    Limits, so a sweep is not read as the shipped law: ``columns`` must already hold the latent factors the link addresses (the way ``generate`` builds
    ``link_inputs``), the whole score including its intercept is scaled, and the heteroscedastic term, prevalence shift and label corruption that
    ``generate`` applies are NOT included (04-F15).
    """
    knob_rng = stream_for(spec.root_seed, spec.name, "knobs", target.name)
    score = scale * link_score(target.link, columns, int(spec.n_samples), knob_rng=knob_rng, scale_override=1.0)
    return probability_from_score(score, target.link.kind)


def multiclass_class_scores(link: Any, columns: Dict[str, np.ndarray], n: int, n_classes: int, scale: float, knob_rng: Any = None) -> np.ndarray:
    """Return the ``(n, n_classes)`` class-score matrix of a multiclass link.

    Each class uses its own rotation of the declared additive weights, while the interactions and basis terms of the link apply to every
    class unchanged. Before this, the class scores came from the rotated additive weights alone, so a multiclass target silently dropped
    its interaction and nonlinear terms.
    """
    per_class = rotate_weights(link.coefficients, n_classes)
    columns_out = []
    for weights in per_class:
        class_link = link.model_copy(update={"coefficients": dict(weights), "intercept": 0.0})
        columns_out.append(scale * link_score(class_link, columns, n, knob_rng=knob_rng, scale_override=1.0))
    return np.column_stack(columns_out)


def _generate_non_binary(
    spec: DatasetSpec,
    target: TargetSpec,
    columns: Dict[str, np.ndarray],
    scales: Dict[str, float],
    unit_score: np.ndarray,
    knob_rng: np.random.Generator,
    graph: Any,
    after_target: Any,
    redundancy_groups: Any,
    factors: Dict[str, np.ndarray],
) -> GeneratedDataset:
    """Realise a multiclass, ordinal or count target, with the exact ceiling its own law supplies.

    Kept apart from the binary path rather than folded into it. The binary path bisects a link scale
    against an AUC and shifts an intercept to a prevalence; neither quantity exists for these kinds, and
    routing them through that machinery would produce a ceiling in a metric the target does not have.

    Args:
        spec: The dataset specification.
        target: The target being realised.
        columns: Realised columns, with the derived ancestors already built.
        scales: Pre-standardisation scales, for the truth record.
        unit_score: The link score at unit scale.
        knob_rng: Stream for resolving prior-valued knobs.
        graph: The SCM graph, for realising descendants of the label.
        after_target: Nodes to realise once the label exists.
        redundancy_groups: Redundancy groups from the latent layer.
        factors: Realised latent factors, so a column declaring an unobserved parent can still be built
            here. Passed explicitly rather than closed over: this function is not nested in `generate`,
            and reaching for the name without it is a NameError that only fires on a bed with both a
            non-binary target and a post-target derived column.

    Returns:
        A :class:`GeneratedDataset` whose ``truth.true_mean`` carries the full per-row law -- the ``(n, K)``
        class probabilities, or the Poisson mean -- and whose calibration record carries the exact ceiling.

    Raises:
        ValueError: On a target kind this function does not implement, rather than silently drawing a
            binary label under another kind's name.
    """
    from mlframe.data.datasets._targets_nonbinary import (
        categorical_ceiling,
        count_ceiling,
        count_mean,
        multiclass_probabilities,
        ordinal_probabilities,
        sample_categorical,
        sample_count,
    )

    scale = float(resolve_knob(target.link.scale, knob_rng))
    n = int(spec.n_samples)
    labels_stream = stream_for(spec.root_seed, spec.name, "labels", target.name)
    calibration: Dict[str, Any] = {"requested": None, "achieved_auc": None, "scale": scale, "target_kind": target.kind}
    caveats: List[str] = []

    if target.kind == "multiclass":
        class_scores = multiclass_class_scores(target.link, columns, n, int(target.n_classes), scale, knob_rng)
        law = multiclass_probabilities(class_scores)
        labels = sample_categorical(law, labels_stream)
        calibration.update(categorical_ceiling(law))
        caveats.append(f"multiclass target with {law.shape[1]} classes: the answer key is the UNION of what each class depends on, since every class uses a different rotation of the declared weights")
    elif target.kind == "ordinal":
        score = scale * unit_score
        # Cut points at equally spaced quantiles of the realised score, so the classes carry comparable
        # mass. Fixed cut points would make the class balance a property of the link scale rather than a
        # declaration, and a bed's difficulty would then move with its class balance for no stated reason.
        quantiles = np.linspace(0.0, 1.0, int(target.n_classes) + 1)[1:-1]
        cut_points = np.quantile(score, quantiles)
        law = ordinal_probabilities(score, cut_points)
        labels = sample_categorical(law, labels_stream)
        calibration.update(categorical_ceiling(law))
        calibration["cut_points"] = [float(value) for value in cut_points]
        caveats.append(f"ordinal target with {law.shape[1]} ordered classes on one latent axis: a method treating them as unordered discards most of the signal")
    elif target.kind == "count":
        # unit_score already carries the link intercept (link_score adds it), so the scaled score is the whole exponent.
        law = count_mean(scale * unit_score)
        labels = sample_count(law, labels_stream)
        calibration.update(count_ceiling(law))
        caveats.append("count target: the variance of a Poisson is its mean, so this bed is heteroscedastic by construction and a constant-variance scorer is mis-weighted on the largest rows")
    else:
        raise ValueError(f"target kind {target.kind!r} has no non-binary implementation; a binary label under its name would be worse than this error")

    if after_target:
        realize_derived(after_target, graph, columns, scales, target.name, {target.name: labels}, spec.root_seed, spec.name, latent_values=factors)
    columns, missing_caveats = apply_missingness(spec.missingness, columns, spec.root_seed, spec.name, knob_rng)

    structural = build_ground_truth(spec, target_name=target.name, redundancy_groups=redundancy_groups, regions=link_regions(target.link))
    truth = replace(
        structural,
        features={name: replace(entry, pre_standardization_scale=scales.get(name)) for name, entry in structural.features.items()},
        # `true_prob` stays None on purpose: it is documented as the BINARY law, and the full law for these
        # kinds is a matrix or a rate rather than one probability per row. It lives in `true_mean`.
        true_prob=None,
        true_mean=law,
        caveats=tuple(list(structural.caveats) + missing_caveats + caveats),
    )
    return GeneratedDataset(frame=_assemble_frame(spec, columns), target=pd.Series(labels, name=target.name), truth=truth, calibration=calibration)
