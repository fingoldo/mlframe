"""Audit 2026-11-20 finding 31-F9: refresh-all reports what it tuned, and a run that tuned nothing is a failure.

refresh-all used to print the spec count it discovered, tune whatever pyutilz ``retune_all`` re-discovered, and always return 0. It now sweeps the
discovered specs through ``cmd_ensure(force=True)`` (one child process per kernel, no import-everything ``retune_all``), whose exit code is the failure
signal: a sweep that persisted no regions is a failure there (31-F2). The test stubs ``cmd_ensure`` with a failed run and checks that refresh-all
passes that code on and prints no ``Refreshing all N spec(s)`` claim of its own.
"""

from mlframe.system import kernel_tuning_cache as kc


def test_refresh_all_with_nothing_tuned_fails(monkeypatch, capsys):
    """A failed forced ensure gives its exit code back unchanged and no 'Refreshing all N spec(s)' claim."""
    calls = []

    def _failed_ensure(specs, **kwargs):
        """Stand in for a forced run in which no sweep persisted anything."""
        calls.append((specs, kwargs))
        return 2

    monkeypatch.setattr(kc, "cmd_ensure", _failed_ensure)
    specs = {"a": object(), "b": object()}
    code = kc.cmd_refresh_all(specs)
    out = capsys.readouterr().out
    assert code == 2
    assert calls == [(specs, {"force": True})]
    assert "spec(s)" not in out
