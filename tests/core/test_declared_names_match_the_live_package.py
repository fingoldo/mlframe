"""The meta-tests read what the package declares from its source (``tests/test_meta/_declared.py``): here each answer is compared with the imported package."""

from __future__ import annotations

import inspect
import typing

import pytest
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from mlframe.training import configs
from tests.test_meta import _declared
from tests.test_meta._repo_files import PACKAGE_DIR

_LIVE = {name: cls for name, cls in inspect.getmembers(configs, inspect.isclass) if issubclass(cls, BaseModel) and cls is not BaseModel}
_READ = {cls.name: cls for cls in _declared.config_classes()}


def _literal_strings(annotation: object) -> set[str]:
    """The strings of every ``Literal`` in a live annotation."""
    if typing.get_origin(annotation) is typing.Literal:
        return {value for value in typing.get_args(annotation) if isinstance(value, str)}
    return set().union(*map(_literal_strings, typing.get_args(annotation)))


def test_every_live_config_class_is_read():
    """No model of the public module is missed, and nothing else is taken for one."""
    assert set(_READ) == set(_LIVE)


@pytest.mark.parametrize("name", sorted(_LIVE))
def test_a_config_class_is_read_as_it_is(name):
    """Fields, docstring, choices and literal defaults are those of the live class."""
    live, read = _LIVE[name], _READ[name]
    assert set(read.model_fields) == set(live.model_fields)
    assert read.doc == (live.__dict__.get("__doc__") or "")
    for field, info in live.model_fields.items():
        assert set(read.model_fields[field].choices) == _literal_strings(info.annotation), field
        assert read.model_fields[field].required == info.is_required(), field
        if read.model_fields[field].default is not _declared.NO_LITERAL:
            assert read.model_fields[field].default == info.default, field


def test_every_literal_default_of_the_discovery_config_is_read():
    """The gate on ``getattr`` fallbacks judges by these defaults: one that is not read is one it does not check."""
    live = _LIVE["CompositeTargetDiscoveryConfig"].model_fields
    unread = [name for name, field in _READ["CompositeTargetDiscoveryConfig"].model_fields.items() if field.is_required()]
    assert [name for name in unread if live[name].default is not PydanticUndefined] == []


def test_the_name_lists_are_those_of_the_package():
    """Transforms, FE rosters, setstate defaults, the discovery version and the MRMR optimizer."""
    from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_roster_attrs
    from mlframe.feature_selection.filters.mrmr import MRMR, _mrmr_setstate_defaults
    from mlframe.training.composite.discovery import _algo_version
    from mlframe.training.composite.transforms import TRANSFORMS_REGISTRY

    filters = PACKAGE_DIR / "feature_selection" / "filters"
    assert _declared.transform_names() == set(TRANSFORMS_REGISTRY)
    assert _declared.literal(filters / "_mrmr_fit_impl" / "_fe_roster_attrs.py", "FE_ROSTER_ATTRS") == _fe_roster_attrs.FE_ROSTER_ATTRS
    assert set(_declared.dict_keys(filters / "mrmr" / "_mrmr_setstate_defaults.py", "_SETSTATE_LEGACY_DEFAULTS")) == set(
        _mrmr_setstate_defaults._SETSTATE_LEGACY_DEFAULTS
    )
    version = PACKAGE_DIR / "training" / "composite" / "discovery" / "_algo_version.py"
    assert _declared.literal(version, "DISCOVERY_ALGO_VERSION") == _algo_version.DISCOVERY_ALGO_VERSION
    assert _declared.mrmr_default("fe_optimizer") == inspect.signature(MRMR.__init__).parameters["fe_optimizer"].default
