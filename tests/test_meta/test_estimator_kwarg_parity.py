"""Meta-test — for every per-estimator ``<flavor>_kwargs`` config field (``cb_kwargs``, ``lgb_kwargs``, ``xgb_kwargs``, ``hgb_kwargs``, ``mlp_kwargs``,
``ngb_kwargs``, ``rfecv_kwargs``), the production code must contain at least one site that splat-unpacks the field into a kwargs-style sink (``**hgb_kwargs``,
``HGB_GENERAL_PARAMS.update(hgb_kwargs)``, or a direct ``HistGradientBoosting*`` construction immediately downstream of the kwarg).

Catches the failure mode encountered in the audit-2026-04-28 sweep: the typed ``ModelHyperparamsConfig`` had ``hgb_kwargs`` and ``ngb_kwargs`` defined, but no
caller pulled them out of the config — the only consumer was ``helpers.py:get_training_configs`` which accepted a *standalone* ``hgb_kwargs`` parameter (not the
typed-config field). Adding a new estimator family to the typed config without wiring would silently no-op until someone debugs it.

The test BUILDS the expectation matrix from ``configs.py`` itself (every field matching ``r"^[a-z]+_kwargs$"`` on every config class), so adding a new estimator
family or a new ``<flavor>_kwargs`` field forces wiring or an explicit skip — no static list to keep in sync.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import pytest

from tests.test_meta._declared import ConfigClass, config_classes

from tests.test_meta._gates_pass import add_scan, universal_newlines
from tests.test_meta._production_text import production_files

# Field name pattern: ``<estimator>_kwargs``. Excludes generic names like ``fit_params`` / ``init_params`` (these aren't estimator-family-specific).
_FLAVOR_KWARGS_RE = re.compile(r"^[a-z]+_kwargs$")

# Hard whitelist for kwargs fields known to be consumed via routes the splat-detector can't see. Cite consumer location.
_KNOWN_INDIRECT_KWARGS: dict[str, str] = {
    # Empty by default; entries are technical debt — drain over time.
}

# Same severity as ``_USER_DEFERRED_DEAD`` in test_config_field_consumption.py — fields surfaced and explicitly deferred.
_USER_DEFERRED_KWARGS: dict[str, str] = {}


def _flavor_kwargs_fields() -> list[tuple[ConfigClass, str]]:
    """Every ``<flavor>_kwargs`` field across every config class."""
    return [(cls, name) for cls in config_classes() for name in cls.model_fields if _FLAVOR_KWARGS_RE.match(name)]


class _Uses(NamedTuple):
    """How often the production source uses one field in each of the ways that matter to :func:`_is_routed`."""

    splats: int = 0  # ``**field`` and ``....update(field)``
    reads: int = 0  # ``field.get(`` and ``field[``
    attributes: int = 0  # ``.field``


_ANY_SPLAT = ""  # the entry that counts the splats of any name


def _uses_in(source: str) -> dict[str, _Uses]:
    """The uses of every ``<flavor>_kwargs`` field that one module names."""
    uses = {_ANY_SPLAT: _Uses(splats=len(re.findall(r"\*\*[A-Za-z_]\w*", source)))}
    for name in {name for _, name in _flavor_kwargs_fields() if name in source}:
        uses[name] = _Uses(
            splats=source.count(f"**{name}") + len(re.findall(rf"\.update\(\s*{name}\s*\)", source)),
            reads=len(re.findall(rf"\b{name}(?:\.get\(|\[)", source)),
            attributes=source.count(f".{name}"),
        )
    return uses


def _summed(by_file: dict) -> dict[str, _Uses]:
    """The uses of all modules together."""
    total: dict[str, _Uses] = {}
    for uses in by_file.values():
        for name, one in uses.items():
            total[name] = _Uses(*map(sum, zip(total.get(name, _Uses()), one)))
    return total


_kwargs_uses = add_scan(production_files, lambda parsed: _uses_in(universal_newlines(parsed.source)), _summed)


def _is_routed(uses: _Uses) -> bool:
    """True if a field with these ``uses`` reaches an estimator constructor.

    Patterns recognised:
      ``**field_name``                — flat kwargs splat into a constructor
      ``....update(field_name)``      — dict merge into a global params dict
                                        (mlframe's ``HGB_GENERAL_PARAMS.update(...)``
                                        pattern in helpers.py)
      ``field_name.get(...)``         — nested-dict access pattern, e.g.
                                        ``mlp_kwargs.get("trainer_params", {})``
                                        used when the kwargs blob is a
                                        dict-of-sub-dicts rather than a flat
                                        keyword bundle (multiple sub-keys
                                        proves real reads, not just declaration)
      ``field_name[...]``             — bracket-form dict access
      ``cfg.field_name``              — typed access on a config instance
                                        followed by a ``**<local>`` splat
                                        elsewhere in the corpus (extract-then-
                                        splat pattern from ``model_dump`` paths)

    Bare attribute access ``.field_name`` alone is NOT enough — the field must demonstrably reach a constructor. (Matches the audit's intent:
    ``cb_fit_params`` showing up in a comment doesn't prove the params reach CatBoost.)
    """
    # Two reads at least: a single boilerplate `field_name.get("x", default)` does not wire the user's value through.
    if uses.splats or uses.reads >= 2:
        return True
    # Extract-then-splat: ``cfg.field_name`` extracted into a local that's later ``**``-splatted. Two-pass approximation: any ``.field_name`` plus any ``**<local>``
    # in the corpus means *some* extract-and-splat pipeline could exist. Brittle but correct on observed mlframe patterns.
    return bool(uses.attributes and _kwargs_uses()[_ANY_SPLAT].splats)


def test_every_estimator_kwarg_routes_to_a_constructor():
    """Every estimator kwarg routes to a constructor."""
    uses = _kwargs_uses()
    fields = _flavor_kwargs_fields()
    assert fields, "no <flavor>_kwargs fields found — class enumeration broken or naming convention changed (test should be updated)."

    unrouted: list[tuple[str, str]] = []
    for cls, field_name in fields:
        qualified = f"{cls.name}.{field_name}"
        if qualified in _KNOWN_INDIRECT_KWARGS:
            continue
        if qualified in _USER_DEFERRED_KWARGS:
            continue
        if not _is_routed(uses.get(field_name, _Uses())):
            unrouted.append((qualified, field_name))

    if unrouted:
        lines = [f"{q}  (no kwargs splat / .update / typed extraction found)" for q, _ in unrouted]
        pytest.fail(
            f"{len(unrouted)} per-estimator kwargs field(s) declared on a "
            f"config class but never threaded into a constructor. Add an "
            f"``estimator(**{{kwarg}})`` site or a ``GLOBAL_PARAMS.update("
            f"{{kwarg}})`` site, OR whitelist with reasoning in "
            f"_KNOWN_INDIRECT_KWARGS / _USER_DEFERRED_KWARGS:\n  " + "\n  ".join(lines)
        )
