"""31-F13: only a call that resolves to the registry's kernel_tuner marks a module as registering."""

import pytest

from mlframe.system.kernel_tuning_cache._discovery import _registers_a_tuner

REG = "pyutilz.performance.kernel_tuning.registry"


@pytest.mark.parametrize(
    "src, expected",
    [
        (f"from {REG} import kernel_tuner\n@kernel_tuner(name='a')\ndef f(): pass\n", True),
        (f"from {REG} import kernel_tuner as kt\n@kt(name='a')\ndef f(): pass\n", True),
        ("from pyutilz.performance.kernel_tuning import registry\n@registry.kernel_tuner(name='a')\ndef f(): pass\n", True),
        ("from pyutilz.performance.kernel_tuning import registry as r\n@r.kernel_tuner(name='a')\ndef f(): pass\n", True),
        (f"import {REG} as r\n@r.kernel_tuner(name='a')\ndef f(): pass\n", True),
        (f"import {REG}\n@{REG}.kernel_tuner(name='a')\ndef f(): pass\n", True),
        ("obj = object()\nobj.kernel_tuner(1)\n", False),
        ("# kernel_tuner mentioned only in a comment\nx = 1\n", False),
    ],
)
def test_attribute_calls_must_resolve_to_registry(tmp_path, src, expected):
    """Test attribute calls must resolve to registry."""
    path = tmp_path / "m.py"
    path.write_text(src, encoding="utf-8")
    assert _registers_a_tuner(path) is expected


def test_preset_module_list_skips_the_package_walk(monkeypatch):
    """31-F8: a child given the parent's list imports from it and never scans the package."""
    from mlframe.system.kernel_tuning_cache import _discovery as d

    monkeypatch.setenv(d.MODULES_ENV, "a.b,,c.d")
    monkeypatch.setattr(d, "_scan_registering_modules", lambda package: (_ for _ in ()).throw(AssertionError("walked")))
    assert list(d.registering_modules("mlframe")) == ["a.b", "c.d"]
    monkeypatch.delenv(d.MODULES_ENV)
    monkeypatch.setattr(d, "_scan_registering_modules", lambda package: iter(["x.y"]))
    assert list(d.registering_modules("mlframe")) == ["x.y"]


def test_run_sweep_hands_the_discovered_list_to_the_child(monkeypatch):
    """Test run sweep hands the discovered list to the child."""
    from mlframe.system.kernel_tuning_cache import _ensure as e

    monkeypatch.setattr(e, "last_discovered_modules", lambda: ("m.one", "m.two"))
    seen = {}

    class _P:
        """Stub completed process."""
        returncode = 0

    monkeypatch.setattr(e.subprocess, "run", lambda cmd, **kw: seen.update(kw) or _P())
    out = e._run_sweep(type("S", (), {"kernel_name": "k"})(), 5.0)
    assert out == ("ok", "")
    assert seen["env"][e.MODULES_ENV] == "m.one,m.two"
