"""Meta-test — every Pydantic config field defined in ``mlframe/training/configs.py`` must be referenced by at least one production-side consumer (anything in
``mlframe/`` outside ``tests/``).

Catches the failure mode where a Field is added to a config model but never threaded into the trainer / strategy / pipeline that should consume it.
Symptoms: silent no-op flag, "I configured X=True but nothing changed"
debugging sessions, dead config bloat that obscures the real surface area.

Static check, no fixtures, no DB. Runs in <1 s on the full configs.py.

Ported from glossum-backend's ``tests/test_storage/test_loaded_fields_used.py`` (originally for ``enrichment_loader`` return-dict keys; the ML analogue is
Pydantic field consumption).
"""

from __future__ import annotations

import re

import pytest


from tests.test_meta._declared import ConfigClass, config_classes
from tests.test_meta._production_text import found_in_production

# Fields the maintainer has surfaced and explicitly chose to defer cleanup on (suspected dead but kept around pending decision). Treated like
# ``_KNOWN_INDIRECT_CONSUMERS`` for test-pass purposes; separated only so the technical debt stays visible at file scope. Drain to zero over time. When wiring or
# deleting one of these, remove the corresponding line here.
_USER_DEFERRED_DEAD: dict[str, str] = {
    "FairnessConfig.protected_attributes": "duplicate of behavior_config.fairness_features (core.py:1545)",
    "FairnessConfig.fairness_metrics": "name collides with metrics.compute_fairness_metrics function",
    # 2026-05-15 — new entries surfaced after the src/ migration; same pattern as the shadowed-by-kwarg cluster above, kept as deferred-dead until the responsible
    # subsystem author rewires.
    "AutoMLConfig.automl_show_fi": "shadowed by FeatureSelectionConfig.show_fi; AutoML branch reads the latter",
    "EnsemblingConfig.accumulator": "accumulator strategy knob — single-strategy hardcoded in current build",
    "PreprocessingBackendConfig.fallback_to_sklearn": "auto-fallback already implicit in pipeline.py:_apply_polars_ds; flag never read",
    "QuantileRegressionConfig.point_estimate_alpha": "point estimate currently hardcoded to 0.5 (median) inside quantile dispatch",
    "QuantileRegressionConfig.coverage_pairs": "coverage_pairs validator exists on the config but reporting path uses alphas directly",
    "SliceStableESConfig.pareto_risk_quantile": "Pareto-aware best_iter selection knob; the slice-stable ES infrastructure shipped without the Pareto-front consumer (referenced only in roadmap docstring at _slice_pareto_plot.py). Kept for the upcoming Pareto-aware selector wave.",
}


# Field names defined on Pydantic's BaseModel itself or on our ``BaseConfig`` helper that don't represent user-facing config (validators, model_config).
_PYDANTIC_INTERNAL = {
    "model_config",
    "model_fields",
    "model_computed_fields",
    "model_extra",
    "model_fields_set",
}

# Hard whitelist — fields known to be consumed by indirect routes a static grep can't see (e.g. via ``getattr(cfg, name)`` in a loop, exposed as a CLI flag
# elsewhere). Each entry MUST cite the consumer location. Keep this list small and audited; entries grow technical debt.
_KNOWN_INDIRECT_CONSUMERS: dict[str, str] = {
    # Example shape (uncomment / extend as needed):
    # "TrainingControlConfig.experimental_flag": "consumed by getattr loop in trainer.py:NNN",
}

def _class_to_var_candidates(cls_name: str) -> set[str]:
    """Heuristic snake-case names a Pydantic instance of ``cls_name`` is likely to be bound to in calling code.

    Matches the common patterns we observed in mlframe:
      ``TrainingBehaviorConfig`` → ``training_behavior_config`` |
      ``training_behavior`` | ``behavior_config``
      ``ModelHyperparamsConfig`` → ``model_hyperparams_config`` |
      ``model_hyperparams`` | ``hyperparams_config``
      ``LinearModelConfig`` → ``linear_model_config`` | ``linear_model``
      | ``model_config`` (less specific — kept anyway since it's still
      a valid ``.model_dump`` source).
    """
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", cls_name).lower()
    short = snake.replace("_config", "")
    candidates = {snake, short}
    parts = short.split("_")
    if parts:
        candidates.add(parts[-1] + "_config")  # behavior_config / hyperparams_config
    return candidates


def _class_is_dumped(cls: ConfigClass, found: set[str]) -> bool:
    """True if any plausibly-named instance variable of this class has ``.model_dump(`` called on it in the corpus.

    When code does ``**cfg.model_dump()`` or ``other_dict.update(cfg.model_dump())``, every public field flows out as a kwarg / dict key — so a static grep on the
    bare field name would miss the indirect consumer. This detector exempts the whole class from the "unused" check in those cases.

    Heuristic only: snake-cased class-name variants must appear immediately before ``.model_dump(``. Brittle if callers name their variable in creative ways;
    ``_KNOWN_INDIRECT_CONSUMERS`` is the explicit-whitelist escape hatch.
    """
    candidates = _class_to_var_candidates(cls.name)
    return any(f"{c}.model_dump(" in found for c in candidates)


def _reference_forms(field_name: str) -> tuple[str, ...]:
    """The texts that count as a use of a field: ``cfg.foo``, ``d["foo"]``, ``d['foo']`` and ``foo=...``."""
    return (f".{field_name}", f'"{field_name}"', f"'{field_name}'", f"{field_name}=")


def _is_referenced(field_name: str, found: set[str]) -> bool:
    """Heuristic: any of :func:`_reference_forms` counts as a consumer reference."""
    return any(form in found for form in _reference_forms(field_name))


_CANARIES = ("target", "verbose", "random_state")


def _searched_texts() -> set[str]:
    """Every text that the tests below ask for."""
    classes = config_classes()
    dumps = {f"{name}.model_dump(" for cls in classes for name in _class_to_var_candidates(cls.name)}
    return dumps.union(*(_reference_forms(name) for name in (*_CANARIES, *(field for cls in classes for field in cls.model_fields))))


_found_texts = found_in_production(_searched_texts)


# ---------------------------------------------------------------------------
# Self-tests for the heuristic itself — these guard against the harness silently degrading (e.g. path bug → empty corpus → 0 false negatives, every field is
# "consumed" because no field can be found) and the heuristic-pattern set rotting out from under us.
# ---------------------------------------------------------------------------


def test_known_consumed_fields_actually_grep():
    """Self-test: a field every reader knows is heavily consumed (e.g. ``DataConfig.target``) MUST be found by ``_is_referenced``. If it isn't, ``_is_referenced``
    regressed and the test will gloss over real bugs as "consumed" by accident.
    """
    found = _found_texts()
    missing = [c for c in _CANARIES if not _is_referenced(c, found)]
    assert not missing, f"_is_referenced canary check failed for {missing}: heuristic is broken (or the corpus is empty / mis-resolved)."


def test_every_config_field_has_a_consumer():
    """Every declared config field must be referenced somewhere outside its own class."""
    found = _found_texts()
    classes = config_classes()
    assert classes, "no BaseConfig subclasses found in mlframe.training.configs"

    # Pre-compute, once per class, whether the class is splatted via ``cfg.model_dump()`` somewhere — every field of such a class flows through implicitly even if its
    # bare name doesn't appear elsewhere.
    splatted_classes = {cls.name for cls in classes if _class_is_dumped(cls, found)}

    unused: list[str] = []
    checked = 0
    for cls in classes:
        is_splatted = cls.name in splatted_classes
        for field_name in cls.model_fields:
            if field_name in _PYDANTIC_INTERNAL:
                continue
            qualified = f"{cls.name}.{field_name}"
            if qualified in _KNOWN_INDIRECT_CONSUMERS:
                continue
            if qualified in _USER_DEFERRED_DEAD:
                continue
            checked += 1
            if is_splatted:
                # Class is dumped to a dict somewhere — fields are auto-consumed via the splat. Don't penalize.
                continue
            if not _is_referenced(field_name, found):
                unused.append(qualified)

    assert checked > 50, f"only {checked} config fields audited — class enumeration broken?"
    if unused:
        msg = (
            f"{len(unused)} config fields defined in mlframe.training.configs "
            f"have no production-side consumer. Either thread them into the "
            f"trainer / strategy / pipeline that should read them, OR remove "
            f"the unused field, OR add an entry to _KNOWN_INDIRECT_CONSUMERS "
            f"with the consumer file:line documented, OR (when intentionally "
            f"deferred) add to _USER_DEFERRED_DEAD with reasoning:\n  " + "\n  ".join(unused)
        )
        pytest.fail(msg)
