"""Meta-test — every BaseModel-typed field on a config class (a *sub-config* field) must demonstrably reach the trainer / pipeline that should consume it.

Catches the failure mode encountered in the audit-2026-04-28 sweep:
``TrainingConfig`` declared ``linear_config: LinearModelConfig`` and ``behavior: TrainingBehaviorConfig`` as sub-configs, but ``train_and_evaluate _model``
accepted standalone parameters named ``linear_model_config`` and ``behavior_config`` instead — so any TrainingConfig.linear_config / .behavior the user
populated was silently discarded. The orphaned fields were *structurally* unused even though their CLASS name appeared elsewhere in the corpus (because the
trainer used the SAME class but a different field name).

The test enumerates every sub-config field on every parent config and asserts that the literal field name (``cfg.linear_config``, ``cfg.behavior``) appears in
the production corpus — NOT just the underlying class name. A class can be instantiated freely; only the *field-on-parent-config* path is policed here.
"""

from __future__ import annotations


import pytest

from tests.test_meta._declared import ConfigClass, config_classes

from tests.test_meta._production_text import found_in_production

# Hard whitelist for sub-config fields known to be consumed via routes the bare-name grep can't see. Cite consumer location.
_KNOWN_INDIRECT_SUBCONFIGS: dict[str, str] = {}

# User-deferred, mirrors the same list in test_config_field_consumption.py but scoped to sub-config fields so the failure message is targeted.
_USER_DEFERRED_SUBCONFIGS: dict[str, str] = {}


def _subconfig_fields() -> list[tuple[ConfigClass, str]]:
    """Every field whose annotation names a config class, also inside ``Optional[...]`` or ``Union[...]``."""
    models = {cls.name for cls in config_classes()}
    return [(cls, name) for cls in config_classes() for name, field in cls.model_fields.items() if field.type_names & models]


def _is_threaded(field_name: str, found: set[str]) -> bool:
    """A sub-config field is threaded if its bare name appears as an attribute access (``cfg.field_name``) OR a kwarg pass-through (``field_name=...``) somewhere in
    production code.
    """
    return f".{field_name}" in found or f"{field_name}=" in found


_field_uses = found_in_production(lambda: [text for _, name in _subconfig_fields() for text in (f".{name}", f"{name}=")])


def test_every_subconfig_field_is_threaded():
    """Every subconfig field is threaded."""
    found = _field_uses()
    fields = _subconfig_fields()
    assert fields, "no BaseModel-typed sub-config fields found"

    orphaned: list[str] = []
    for cls, field_name in fields:
        qualified = f"{cls.name}.{field_name}"
        if qualified in _KNOWN_INDIRECT_SUBCONFIGS:
            continue
        if qualified in _USER_DEFERRED_SUBCONFIGS:
            continue
        if not _is_threaded(field_name, found):
            orphaned.append(qualified)

    if orphaned:
        pytest.fail(
            f"{len(orphaned)} sub-config field(s) declared on a parent "
            f"config but never read by production code (bare field name "
            f"never appears as ``.{{name}}`` or ``{{name}}=``). The class "
            f"may be used elsewhere — only this PATH (parent.field) is "
            f"orphaned. Either thread the field through the trainer / "
            f"pipeline, OR rename the trainer kwarg to match, OR whitelist "
            f"with reasoning:\n  " + "\n  ".join(orphaned)
        )
