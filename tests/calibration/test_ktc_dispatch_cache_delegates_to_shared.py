"""The calibration dispatcher no longer carries its own kernel-tuning-cache loader; it uses the shared one."""

import sys

from mlframe import _ktc_dispatch_shared
from mlframe.calibration import _ktc_dispatch


def test_get_cache_returns_what_the_shared_helper_returns(monkeypatch) -> None:
    """Patching the shared loader changes what the calibration dispatcher sees."""
    sentinel = object()
    monkeypatch.setattr(_ktc_dispatch, "get_ktc_cache", lambda: sentinel)
    assert _ktc_dispatch._get_cache() is sentinel


def test_non_import_error_is_warned_by_shared_helper(monkeypatch, caplog) -> None:
    """A singleton failure surfaces as a WARNING from the shared module, not a debug line."""

    class _Broken:
        """Fake filters module whose singleton accessor raises."""

        @staticmethod
        def get_kernel_tuning_cache():
            """Raise to emulate a failing singleton."""
            raise RuntimeError("boom")

    monkeypatch.setitem(sys.modules, "mlframe.feature_selection.filters", _Broken)
    with caplog.at_level("WARNING", logger=_ktc_dispatch_shared.logger.name):
        assert _ktc_dispatch._get_cache() is None
    assert any("failed" in r.getMessage() for r in caplog.records)
