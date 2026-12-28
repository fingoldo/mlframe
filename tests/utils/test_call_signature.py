"""``mlframe.utils.call_signature`` answers from the signature, never from an error raised inside the callee."""

from __future__ import annotations

import pytest

from mlframe.utils.call_signature import callable_accepts_param, fit_takes_target


class _Supervised:
    """An estimator that needs a target."""

    def fit(self, X, y):
        """Two positional arguments."""


class _Unsupervised:
    """An estimator without a target."""

    def fit(self, X):
        """One positional argument."""


class _OptionalTarget:
    """An estimator that takes a target when there is one."""

    def fit(self, X, y=None, *, sample_weight=None):
        """The usual sklearn signature."""


class _KeywordTarget:
    """An estimator whose target cannot be passed by position."""

    def fit(self, X, *, y):
        """The target by keyword only."""


class _Builtin:
    """An estimator whose signature cannot be read."""

    fit = dict.update  # no readable signature


@pytest.mark.parametrize("estimator, takes", [(_Supervised(), True), (_Unsupervised(), False), (_OptionalTarget(), True), (_KeywordTarget(), False), (_Builtin(), True)])
def test_fit_takes_target_reads_the_signature(estimator, takes):
    """A target is passed by position only where ``fit`` takes one there, or where nothing can be read."""
    assert fit_takes_target(estimator) is takes


def test_callable_accepts_a_declared_name_or_any_keyword():
    """A declared name, ``**kwargs`` and an unreadable signature all accept the argument."""
    assert callable_accepts_param(_OptionalTarget().fit, "sample_weight") is True
    assert callable_accepts_param(_Supervised().fit, "sample_weight") is False
    assert callable_accepts_param(lambda **kw: kw, "sample_weight") is True
    assert callable_accepts_param(dict.update, "sample_weight") is True
