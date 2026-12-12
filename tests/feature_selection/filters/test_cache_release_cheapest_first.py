"""Under low memory the stage caches are released cheapest-to-rebuild first, and only until the free-RAM floor is met again."""

from mlframe.feature_selection.filters import _cache_release as CR


def _setup(monkeypatch, free_after):
    """Three releasers of costs 2, 0, 1; ``free_after[i]`` is the free RAM the probe reports after the i-th release (the first probe is the low reading)."""
    calls = []
    costly, cheap, mid = (lambda: (calls.append("costly"), 10)[1]), (lambda: (calls.append("cheap"), 10)[1]), (lambda: (calls.append("mid"), 10)[1])
    monkeypatch.setattr(CR, "_RELEASERS", [costly, cheap, mid])
    monkeypatch.setattr(CR, "_COSTS", {costly: 2, cheap: 0, mid: 1})
    monkeypatch.setattr(CR, "_cupy_pools", lambda: [])  # the pool release after each cache sees no pool: the counts are the three fakes' alone
    readings = iter([CR._LOW_FREE_BYTES - 1, *free_after])
    monkeypatch.setattr(CR, "host_memory", lambda: (next(readings), 16 * 1024**3))
    return calls


def test_stops_once_the_floor_is_met(monkeypatch):
    """The cheap release restores the floor: the costly cache is kept."""
    calls = _setup(monkeypatch, [CR._LOW_FREE_BYTES])
    assert CR.release_if_memory_low() == 10
    assert calls == ["cheap"]


def test_releases_in_cost_order_until_all_when_still_low(monkeypatch):
    """Still below the floor after each release: every cache goes, cheapest first."""
    low = CR._LOW_FREE_BYTES - 1
    calls = _setup(monkeypatch, [low, low, low])
    assert CR.release_if_memory_low() == 30
    assert calls == ["cheap", "mid", "costly"]


def test_basis_memo_is_registered_as_the_costliest():
    """The basis expansion memo is dropped after the default-cost caches."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_basis_memo as B

    assert CR._COSTS[B._release_basis_memo] == 2
    assert CR._COSTS[CR._release_cached_device_blocks] == 0
