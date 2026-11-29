"""12-F55: the vote rule lives in HybridSelector._chosen_clusters; a bench subclass re-emitting clusters reuses it (fi_guard and best-supported fallback included)."""

import sys
from pathlib import Path

from mlframe.feature_selection.hybrid_selector import HybridSelector

_FS_HYBRID = Path(__file__).resolve().parents[2] / "src/mlframe/feature_selection/_benchmarks/fs_hybrid"


def _selector(vote=2, fi_guard=False):
    """A selector with hand-set shared state: clusters A (a1, a2), B (b1), C (c1)."""
    h = HybridSelector(vote=vote, fi_guard=fi_guard)
    h.cluster_of_ = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    h.members_ = {"A": ["a1", "a2"], "B": ["b1"], "C": ["c1"]}
    h.fi_ = {"a1": 0.5, "a2": 0.4, "b1": 0.01, "c1": 0.3}
    return h


def test_consensus_and_best_supported_fallback():
    """With vote=3 nothing reaches the vote, so the best-supported clusters are kept rather than every pick."""
    member_sel = {"m1": ["a1", "b1"], "m2": ["a2"], "m3": ["c1"]}
    cols = ["a1", "a2", "b1", "c1"]
    chosen, votes = _selector(vote=3)._chosen_clusters(member_sel, cols)
    assert chosen == ["A"] and votes["A"] == {"m1", "m2"}


def test_fi_guard_drops_a_weak_single_member_cluster():
    """fi_guard on: single-voter B (FI 0.01) falls under the consensus floor; off: it stays."""
    member_sel = {"m1": ["a1", "b1"], "m2": ["a2"]}
    cols = ["a1", "a2", "b1", "c1"]
    assert set(_selector(vote=1, fi_guard=False)._chosen_clusters(member_sel, cols)[0]) == {"A", "B"}
    assert set(_selector(vote=1, fi_guard=True)._chosen_clusters(member_sel, cols)[0]) == {"A"}


def test_bench_subclass_delegates_to_prod_rule():
    """The conf-rep bench's _kept_clusters is prod's _chosen_clusters, so it follows fi_guard."""
    sys.path.insert(0, str(_FS_HYBRID))
    try:
        import round4_conf_rep_bench as bench
    finally:
        sys.path.remove(str(_FS_HYBRID))
    h = _selector(vote=1, fi_guard=True)
    h.__class__ = bench.ConfRepHybrid
    member_sel = {"m1": ["a1", "b1"], "m2": ["a2"]}
    assert h._kept_clusters(member_sel, ["a1", "a2", "b1", "c1"])[0] == ["A"]
