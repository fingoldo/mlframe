"""Meta-test — for every ``Literal[...]`` / ``StrEnum`` field on a Pydantic config in ``mlframe.training.configs``, every enumerable value must appear at least
once in the production corpus.

Catches the failure mode where a new enum variant is added to a config field but the dispatch code that branches on it isn't updated — the variant becomes an
"accept-the-input-but-do-nothing" sink. Symptoms:
``cfg.strategy="stacking"`` silently falls into the auto path because no branch matches "stacking".

Heuristic: collect every Literal/Enum-typed field, walk its allowed
values, grep production corpus (excluding configs.py + tests + docs). A literal whose only mention is the field declaration itself flags.
"""

from __future__ import annotations


import pytest

from tests.test_meta._declared import ConfigClass, config_classes

from tests.test_meta._production_text import found_in_production

# Hard whitelist of (Class.field, value) pairs intentionally accepted-but-not-dispatched-on (e.g. listed for forward-compat with a planned future strategy).
_KNOWN_UNDISPATCHED: set[tuple[str, str]] = set()


def _enum_literal_fields() -> list[tuple[ConfigClass, str, tuple[str, ...]]]:
    """Every field with a ``Literal`` of strings across every config class (integers are not looked for: too many false positives)."""
    return [(cls, name, field.choices) for cls in config_classes() for name, field in cls.model_fields.items() if field.choices]


_quoted_values = found_in_production(lambda: [quote + value + quote for _, _, values in _enum_literal_fields() for value in values for quote in ("'", '"')])


def test_every_enum_value_is_dispatched_on():
    """Every enum value is dispatched on."""
    quoted_in_code = _quoted_values()
    fields = _enum_literal_fields()
    # A hard failure, not a skip: an empty corpus means the package moved or was renamed, which is exactly
    # when this police most needs to speak up. Skipping would report green over zero coverage.
    assert fields, "no Literal/Enum fields found in configs -- the corpus is empty, so this test policed nothing"

    undispatched: list[str] = []
    total_values = 0
    for cls, field_name, values in fields:
        for value in values:
            total_values += 1
            qualified = f"{cls.name}.{field_name}"
            if (qualified, value) in _KNOWN_UNDISPATCHED:
                continue
            # Look for the literal value as a string in the corpus. Quoted ``"value"`` or ``'value'`` — exact match avoids partial collisions (e.g. "auto" vs "automatic").
            quoted = (f'"{value}"', f"'{value}'")
            if any(q in quoted_in_code for q in quoted):
                continue
            undispatched.append(f"{qualified} = {value!r}")

    assert total_values >= 5, f"only {total_values} Literal/Enum string values found — extraction broken or no string-enum fields exist."
    if undispatched:
        pytest.fail(
            f"{len(undispatched)} Literal/Enum value(s) declared on a config "
            f"field but never appear as a quoted string in production code. "
            f'Either dispatch on them (``if cfg.strategy == "..."``), OR '
            f"remove the unused variant from the Literal[...], OR whitelist "
            f"in _KNOWN_UNDISPATCHED with reasoning:\n  " + "\n  ".join(undispatched)
        )
