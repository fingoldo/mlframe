"""The permutation draw of the binned-agg null follows the kernel-tuning cache (``fe_binagg_perms_device``); ``MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS`` as an integer row count wins over it, and a value that is not an integer must be reported."""

from __future__ import annotations

import logging

from mlframe.feature_selection.filters import _binagg_perms_ktc as ktc

_ENV = "MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS"


def test_an_integer_value_is_used_as_is(monkeypatch):
    """The variable is read at every call: 0 means always on the device, and a large value never."""
    monkeypatch.setenv(_ENV, "123")
    assert ktc.use_device_perms(123) is True
    assert ktc.use_device_perms(122) is False
    monkeypatch.setenv(_ENV, "0")
    assert ktc.use_device_perms(1) is True
    monkeypatch.setenv(_ENV, "1000000000")
    assert ktc.use_device_perms(10**7) is False


def test_unset_follows_the_fallback_without_a_cache(monkeypatch):
    """Without the variable and without a cache the row count the switch shipped with (2 million) decides."""
    monkeypatch.delenv(_ENV, raising=False)
    monkeypatch.setattr(ktc, "_SPEC", None)
    assert ktc.use_device_perms(1_999_999) is False
    assert ktc.use_device_perms(2_000_000) is True


def test_a_value_that_is_not_an_integer_warns_and_the_cache_decides(monkeypatch, caplog):
    """A typo in the variable must not silently change which path the null takes: the cache's answer is used and a warning names the bad value."""
    monkeypatch.setenv(_ENV, "2e6")
    monkeypatch.setattr(ktc, "_SPEC", None)
    with caplog.at_level(logging.WARNING):
        assert ktc.use_device_perms(3_000_000) is True
    assert any("'2e6'" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
