"""The dependency-aware numba locator probes each source directory once, not once per kernel, and still returns a usable locator for every kernel."""

import numpy as np

from mlframe import _numba_cache_deps as D


def test_directory_probe_runs_once_per_directory(monkeypatch, tmp_path):
    """Two kernels of one file: one ensure_cache_path, two locators with their own line disambiguators."""
    from numba.core import caching

    calls = []
    orig = caching._CacheLocator.ensure_cache_path

    def spy(self):
        """Count the probes."""
        calls.append(self.get_cache_path())
        return orig(self)

    monkeypatch.setattr(caching._CacheLocator, "ensure_cache_path", spy)
    monkeypatch.setattr(D, "_LOCATOR_OK", {})
    src = tmp_path / "kmod.py"
    src.write_text("def f(a):\n    return a + 1\n\n\ndef g(a):\n    return a * 2\n")
    ns: dict = {}
    exec(compile(src.read_text(), str(src), "exec"), ns)  # nosec B102 - a two-line module this test just wrote
    locs = [D._inner_locator(caching.InTreeCacheLocator, ns[name], str(src)) for name in ("f", "g")]
    assert len(locs) == 2 and all(loc is not None for loc in locs)
    assert len(calls) == 1
    assert locs[0].get_disambiguator() != locs[1].get_disambiguator()


def test_cached_kernel_still_runs():
    """A cache=True kernel in an mlframe module compiles and answers through the memoised locator."""
    from mlframe.feature_selection.filters.bases import _rbf_cell_njit

    out = _rbf_cell_njit(np.zeros(4), 0.0, 1.0)
    np.testing.assert_array_equal(out, np.ones(4))
