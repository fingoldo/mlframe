"""AUD23-04 and AUD23-05: ``merge_stage_state`` called once per group with one ``base`` must not let a later group's value of a new attribute replace an earlier group's, and a stage that REBUILDS a list must not drop what an
earlier stage appended."""

from types import SimpleNamespace

from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_concurrency import merge_stage_state, private_copy, snapshot


def _wave(**attrs):
    """An estimator-like target with the given attributes and the base snapshot of it."""
    target = SimpleNamespace(**attrs)
    return target, snapshot(target)


def test_a_new_list_created_by_two_groups_keeps_both_groups_items():
    """Two merge calls (two groups) with the same base: group 1 fills ``extra_features_``, group 2 fills it too; the target holds both."""
    target, base = _wave(selected=[1])
    g1, g2 = private_copy(target), private_copy(target)
    g1.extra_features_ = ["a", "b"]
    g2.extra_features_ = ["c"]
    merge_stage_state(target, base, [g1])
    merge_stage_state(target, base, [g2])
    assert target.extra_features_ == ["a", "b", "c"]


def test_a_new_dict_and_set_from_two_groups_are_unions():
    """The same for dict (update) and set (union)."""
    target, base = _wave()
    g1, g2 = private_copy(target), private_copy(target)
    g1.names_by_id, g1.seen = {1: "x"}, {1}
    g2.names_by_id, g2.seen = {2: "y"}, {2}
    merge_stage_state(target, base, [g1])
    merge_stage_state(target, base, [g2])
    assert target.names_by_id == {1: "x", 2: "y"} and target.seen == {1, 2}


def test_one_call_with_two_stages_still_concatenates():
    """The single-call behaviour is unchanged."""
    target, base = _wave()
    s1, s2 = private_copy(target), private_copy(target)
    s1.fresh_, s2.fresh_ = [1], [2]
    merge_stage_state(target, base, [s1, s2])
    assert target.fresh_ == [1, 2]


def test_a_rebuilt_list_keeps_what_an_earlier_stage_appended():
    """Stage A appends ``new_a``; stage B rebuilds the list from the base (drops ``old2`` and adds ``new_b``): the target ends with B's list plus A's append."""
    target, base = _wave(feats=["old1", "old2"])
    a, b = private_copy(target), private_copy(target)
    a.feats.append("new_a")
    b.feats = ["old1", "new_b"]
    merge_stage_state(target, base, [a, b])
    assert target.feats == ["old1", "new_b", "new_a"]


def test_a_rebuild_alone_is_the_stage_list_and_an_append_alone_is_unchanged():
    """No earlier append: the rebuilt list as the stage made it. An append alone extends the target."""
    target, base = _wave(feats=["old1", "old2"], other=[1])
    only = private_copy(target)
    only.feats = ["old1"]
    only.other.append(2)
    merge_stage_state(target, base, [only])
    assert target.feats == ["old1"] and target.other == [1, 2]
