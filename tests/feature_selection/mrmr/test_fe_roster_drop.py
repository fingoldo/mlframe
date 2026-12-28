"""The one implementation that takes a dropped column out of every FE roster."""

from __future__ import annotations


def test_the_shared_drop_prunes_every_roster():
    """``drop_from_fe_rosters`` (the one implementation both drop passes call) removes a dropped column from every roster and keeps the rest in order."""
    from types import SimpleNamespace

    from mlframe.feature_selection.filters._mrmr_fit_impl._fe_roster_attrs import FE_ROSTER_ATTRS, drop_from_fe_rosters

    assert len(FE_ROSTER_ATTRS) > 0
    est = SimpleNamespace(**{name: ["keep_a", "gone", "keep_b"] for name in FE_ROSTER_ATTRS})
    drop_from_fe_rosters(est, {"gone"})
    assert all(getattr(est, name) == ["keep_a", "keep_b"] for name in FE_ROSTER_ATTRS)
    bare = SimpleNamespace()
    drop_from_fe_rosters(bare, {"gone"})
    assert all(getattr(bare, name) == [] for name in FE_ROSTER_ATTRS)
