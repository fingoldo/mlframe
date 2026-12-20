"""PairBiasMap answers a batch of pairs from its dense twin, exactly as the per-pair dict probe, and falls back once a mutation it did not see makes the twin stale."""

import pickle

import numpy as np

from mlframe.feature_selection.filters._pair_operand_arrays import PairBiasMap, fill_pair_bias


def _filled(width=40, seed=0):
    """A map filled from every pair of ``width`` columns (operands in both orders)."""
    rng = np.random.default_rng(seed)
    a, b = np.triu_indices(width, 1)
    swap = rng.random(a.size) < 0.5
    pa, pb = np.where(swap, b, a), np.where(swap, a, b)
    m = PairBiasMap()
    fill_pair_bias(m, pa, pb, rng.random(a.size))
    return m


def test_lookup_equals_the_dict_probe():
    """Every pair, in range or not, in either order, reads what ``get((min, max), 0.0)`` reads."""
    m = _filled()
    q = np.random.default_rng(1).integers(0, 45, (2000, 2))
    want = np.array([m.get(tuple(sorted(p)), 0.0) for p in q.tolist()])
    np.testing.assert_array_equal(m.lookup(q[:, 0], q[:, 1]), want)


def test_mutation_outside_fill_makes_the_twin_stale():
    """A direct write is not mirrored, so the batch lookup declines and the caller probes the dict."""
    m = _filled()
    m[(0, 1)] = 9.0
    assert m.lookup(np.array([0]), np.array([1])) is None


def test_pickle_keeps_the_items():
    """A pickled map keeps its items; its twin is stale until the next fill."""
    m = _filled()
    m2 = pickle.loads(pickle.dumps(m))  # nosec B301 - round trip of an object this test just built
    assert isinstance(m2, PairBiasMap) and dict(m2) == dict(m)
    assert m2.lookup(np.array([0]), np.array([1])) is None


def test_gate_batch_uses_the_dense_twin(monkeypatch):
    """resolve_pair_gates_batch reads the biases from the twin and gets the same values as the dict probe."""
    from mlframe.feature_selection.filters._mrmr_fe_step import _pair_gate_batch as G

    m = _filled()
    pairs = [(3, 1), (5, 9), (0, 39), (12, 12)]
    mi = [0.5, 0.4, 0.3, 0.2]
    calls = []
    orig = PairBiasMap.lookup

    def spy(self, a, b):
        """Record the batch lookup."""
        calls.append(len(a))
        return orig(self, a, b)

    monkeypatch.setattr(PairBiasMap, "lookup", spy)
    out = G.resolve_pair_gates_batch(
        pairs, mi, [0.1] * 4, ([0.05] * 4, [0.05] * 4), scalar_resolve=None, self=None, data=None, classes_y=None, _pair_resident=None, _pair_mm_bias=m,
        _pair_maxt_floor=0.0, _synergy_added_idx=None, fe_min_pair_mi_prevalence=1.0, _synergy_prev_resolved=1.0, _prevalence_debias_auto=True, col_codes_cache={},
        conditional_gate=None, relax_verdicts=None,
    )
    assert calls == [4]
    want = [mi[i] - m.get(tuple(sorted(p)), 0.0) for i, p in enumerate(pairs)]
    assert [o[4] for o in out] == want
