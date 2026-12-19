"""A calibration library whose import raises something other than ImportError (netcal pulls pyro, which raised AttributeError on torch 2.16) skips only its own candidates."""

import importlib.abc
import sys

import numpy as np

from mlframe.calibration import post


class _BrokenImport(importlib.abc.MetaPathFinder):
    """Make every import of the named top-level packages fail the way a library broken by a newer torch does."""

    def __init__(self, *roots: str) -> None:
        self.roots = roots

    def find_spec(self, fullname, path=None, target=None):
        """Raise AttributeError for a broken package, defer to the other finders for every other name."""
        if fullname.split(".")[0] in self.roots:
            raise AttributeError("module 'torch.jit' has no attribute 'script'")
        return None


def test_a_library_that_raises_attribute_error_on_import_skips_only_itself(monkeypatch):
    """With netcal's import raising AttributeError the zoo still returns the sklearn candidates and none from netcal."""
    for name in [m for m in sys.modules if m.split(".")[0] == "netcal"]:
        monkeypatch.delitem(sys.modules, name)
    finder = _BrokenImport("netcal")
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    calibrators = post.get_postcalibrators(np.array([0, 1] * 50), num_bins=10)
    libs = {getattr(c, "lib", None) for c in calibrators}
    assert calibrators, "the calibrator zoo came back empty"
    assert "netcal" not in libs
    assert "sklearn" in libs
