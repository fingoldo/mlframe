"""The colorama re-init patch also rebinds the package-level ``colorama.init`` name."""

import pytest


def test_package_level_init_is_idempotent(monkeypatch) -> None:
    """colorama.init() called twice with one signature runs the real init once."""
    colorama = pytest.importorskip("colorama")
    import colorama.initialise as ci

    import mlframe

    calls: list = []

    def fake_init(autoreset=False, convert=None, strip=None, wrap=True):
        """Count real init invocations."""
        calls.append(1)

    monkeypatch.setattr(ci, "init", fake_init)
    monkeypatch.setattr(colorama, "init", fake_init)
    mlframe._patch_colorama_reinit_storm()
    colorama.init()
    colorama.init()
    assert calls == [1]
