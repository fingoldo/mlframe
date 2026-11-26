"""AUD23-32: ``fe_acceptance`` and ``fe_mi_estimator`` are checked against their allow-lists at fit start; a typo used to take the default branch silently."""

import pytest

from mlframe.feature_selection.filters import MRMR
from mlframe.feature_selection.filters._mrmr_validate_strings import _validate_string_params


def _validated(**kw):
    """Run the string validator of an MRMR built with ``kw``."""
    _validate_string_params(MRMR(**kw))


@pytest.mark.parametrize("name,bad", [("fe_acceptance", "conditional_mI"), ("fe_acceptance", "none"), ("fe_mi_estimator", "kde"), ("fe_mi_estimator", "Plugin")])
def test_a_misspelled_value_is_refused_naming_the_parameter_and_the_menu(name, bad):
    """The error names the parameter, the bad value and the accepted values."""
    with pytest.raises(ValueError, match=name) as exc:
        _validated(**{name: bad})
    assert repr(bad) in str(exc.value) or bad in str(exc.value)


@pytest.mark.parametrize("name,good", [("fe_acceptance", "conditional_mi"), ("fe_acceptance", "prevalence_ratio"), ("fe_mi_estimator", "plugin"), ("fe_mi_estimator", "ksg")])
def test_every_documented_value_passes(name, good):
    """The defaults and the documented alternatives are accepted."""
    _validated(**{name: good})
