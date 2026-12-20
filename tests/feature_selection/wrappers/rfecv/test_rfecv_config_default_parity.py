"""The grouped RFECV config models must default every knob to the same value as the flat ``RFECV.__init__`` keyword."""

import inspect

import pytest

from mlframe.feature_selection.wrappers.rfecv import RFECV
from mlframe.feature_selection.wrappers.rfecv._configs import FIConfig, RobustnessConfig, SearchConfig

CONFIG_CLASSES = [SearchConfig, FIConfig, RobustnessConfig]


@pytest.mark.parametrize("config_cls", CONFIG_CLASSES, ids=lambda c: c.__name__)
def test_config_defaults_match_flat_init_defaults(config_cls):
    """Every config field that RFECV.__init__ also exposes carries the identical default."""
    params = inspect.signature(RFECV.__init__).parameters
    shared = [name for name in config_cls.model_fields if name in params]
    assert shared, "the config shares no field with RFECV.__init__"
    mismatches = {
        name: (config_cls.model_fields[name].default, params[name].default) for name in shared if config_cls.model_fields[name].default != params[name].default
    }
    assert not mismatches, f"config default differs from the flat RFECV default: {mismatches}"


def test_must_include_accepts_integer_indices():
    """An ndarray X pins features by integer index, so the config must accept ints as well as names."""
    cfg = RobustnessConfig(must_include=[0, 3], must_exclude=[1])
    assert cfg.must_include == [0, 3]
    assert cfg.must_exclude == [1]
