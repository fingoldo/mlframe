"""Regression test for MRMR audit follow-on fix (2026-07-10): the FE order-2 pair-MI loky PROCESS pool is
now skipped entirely when the batch precompute already covers every candidate pair.

Reproduced live: on a p=249-operand pool (n_pairs=31125), the batch precompute (finding #21's fix) routinely reports "batch-prefilled 31125/31125 pair MIs" --
100% coverage -- yet the code unconditionally still spun up a fresh loky PROCESS pool for the (now fully-redundant) legacy sweep. On this Windows host that pool
spawn was observed to hang for the FULL 300s watchdog bound before falling back to a serial pass that also found nothing to do -- wasting up to 300s per FE
round for zero benefit. The fix computes ``_all_pairs_precomputed`` (a membership scan against ``cached_MIs``/``cached_confident_MIs``) and routes a
fully-covered pool to the cheap serial branch (a fast no-op scan, not a compute pass) instead of ever reaching the loky pool.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

import mlframe.feature_selection.filters._mrmr_fe_step._step_pairmi as step_pairmi_mod


def test_all_pairs_precomputed_flag_true_when_cache_fully_covers_pool():
    """All pairs precomputed flag true when cache fully covers pool."""
    k = 6
    numeric_vars_to_consider = set(range(k))
    all_pairs = list(combinations(range(k), 2))
    cached_MIs = {p: 0.1 for p in all_pairs}
    cached_confident_MIs: dict = {}
    n_pairs = len(all_pairs)

    covered = n_pairs > 0 and all((p in cached_MIs or p in cached_confident_MIs) for p in combinations(numeric_vars_to_consider, 2))
    assert covered is True


def test_all_pairs_precomputed_flag_false_when_one_pair_missing():
    """All pairs precomputed flag false when one pair missing."""
    k = 6
    numeric_vars_to_consider = set(range(k))
    all_pairs = list(combinations(range(k), 2))
    cached_MIs = {p: 0.1 for p in all_pairs[:-1]}  # one pair missing
    cached_confident_MIs: dict = {}
    n_pairs = len(all_pairs)

    covered = n_pairs > 0 and all((p in cached_MIs or p in cached_confident_MIs) for p in combinations(numeric_vars_to_consider, 2))
    assert covered is False


def test_loky_pool_never_constructed_when_pool_fully_precomputed(monkeypatch):
    """Direct integration check: with n_jobs forced high enough to normally reach the loky branch, and the
    pool pre-seeded so every pair is already cached, ``LokyBackend`` must never be instantiated."""
    calls = []

    class _BoomBackend:
        """Groups tests covering BoomBackend."""
        def __init__(self, *a, **kw):
            calls.append((a, kw))
            raise AssertionError("LokyBackend must not be constructed when the pool is fully precomputed")

    monkeypatch.setattr(step_pairmi_mod, "LokyBackend", _BoomBackend)

    n = 300
    k = 12
    rng = np.random.default_rng(0)
    data = rng.integers(0, 4, size=(n, k + 1)).astype(np.int32)
    nbins = np.array([4] * (k + 1), dtype=np.int32)
    target_indices = (k,)
    classes_y = data[:, k].astype(np.int32)
    freqs_y = np.bincount(classes_y).astype(np.float64)
    numeric_vars_to_consider = set(range(k))
    all_pairs = list(combinations(range(k), 2))
    cached_MIs = {(v,): 0.2 for v in range(k)}
    cached_MIs.update({p: 0.1 for p in all_pairs})
    cached_confident_MIs: dict = {}

    class _Fake:
        """Groups tests covering Fake."""
        fe_max_engineered_operands = -1
        fe_escalation_feedforward_enable = True
        _fe_synergy_exhaustive_active_ = False
        feature_names_in_ = [f"f{i}" for i in range(k)]

    cols = [f"f{i}" for i in range(k)] + ["y"]

    step_pairmi_mod.compute_pair_mis_and_floor(
        _Fake(),
        data=data,
        cols=cols,
        nbins=nbins,
        X=None,
        classes_y=classes_y,
        classes_y_safe=classes_y,
        freqs_y=freqs_y,
        target_indices=target_indices,
        cached_MIs=cached_MIs,
        cached_confident_MIs=cached_confident_MIs,
        numeric_vars_to_consider=numeric_vars_to_consider,
        _prevalence_debias_auto=False,
        n_jobs=16,
        prefetch_factor=2,
        parallel_kwargs={"backend": "threading"},
        fe_min_nonzero_confidence=0.99,
        fe_npermutations=10,
        fe_min_pair_mi=0.001,
        fe_min_pair_mi_prevalence=1.05,
        verbose=0,
    )
    assert calls == [], "LokyBackend was constructed despite full pair-MI cache coverage"


def test_batch_covers_every_pair_only_when_the_pairs_are_the_whole_set_once():
    """The coverage check is true for every unordered pair of the ids once (any order, either orientation) and false for a missing, repeated, foreign or self pair."""
    ids = np.array([7, 2, 40, 11, 5])
    pairs = np.array(list(combinations(ids.tolist(), 2)))
    a, b = pairs[:, 0], pairs[:, 1]
    cover = step_pairmi_mod.batch_covers_every_pair
    assert cover(a, b, ids) and cover(b[::-1], a[::-1], ids)
    assert not cover(a[:-1], b[:-1], ids)
    a2, b2 = a.copy(), b.copy()
    a2[0], b2[0] = a[1], b[1]  # a repeat in place of a missing pair: same count
    assert not cover(a2, b2, ids)
    b3 = b.copy()
    b3[0] = 99
    assert not cover(a, b3, ids)
    b4 = b.copy()
    b4[0] = a[0]
    assert not cover(a, b4, ids)
    assert not cover(np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([3]))


def _sweep_case(k: int = 12, n: int = 300):
    """Codes, bins and target of a small pool with every single MI cached and no pair MI cached (the batch precompute fills the pairs)."""
    rng = np.random.default_rng(1)
    data = rng.integers(0, 4, size=(n, k + 1)).astype(np.int32)
    classes_y = data[:, k].astype(np.int32)
    cached_MIs = {(v,): 0.2 for v in range(k)}
    return data, np.array([4] * (k + 1), dtype=np.int32), classes_y, cached_MIs, k


def _run_floor(data, nbins, classes_y, cached_MIs, k):
    """``compute_pair_mis_and_floor`` on the case with the serial sweep."""

    class _Fake:
        """The estimator attributes the step reads."""

        fe_max_engineered_operands = -1
        fe_escalation_feedforward_enable = True
        _fe_synergy_exhaustive_active_ = False
        feature_names_in_ = [f"f{i}" for i in range(k)]

    step_pairmi_mod.compute_pair_mis_and_floor(
        _Fake(), data=data, cols=[f"f{i}" for i in range(k)] + ["y"], nbins=nbins, X=None, classes_y=classes_y, classes_y_safe=classes_y,
        freqs_y=np.bincount(classes_y).astype(np.float64), target_indices=(k,), cached_MIs=cached_MIs, cached_confident_MIs={},
        numeric_vars_to_consider=set(range(k)), _prevalence_debias_auto=False, n_jobs=1, prefetch_factor=2, parallel_kwargs={"backend": "threading"},
        fe_min_nonzero_confidence=0.99, fe_npermutations=10, fe_min_pair_mi=0.001, fe_min_pair_mi_prevalence=1.05, verbose=0,
    )
    return cached_MIs


def test_the_sweep_is_skipped_when_the_batch_covers_every_pair_with_the_same_cache(monkeypatch):
    """With the batch covering every pair and every single cached the serial sweep does not run, and the cache equals the one the sweep leaves."""
    import mlframe.feature_selection.filters.mrmr as mrmr_mod

    data, nbins, classes_y, cached, k = _sweep_case()
    with monkeypatch.context() as m:
        m.setattr(step_pairmi_mod, "batch_covers_every_pair", lambda *a: False)
        with_sweep = _run_floor(data, nbins, classes_y, dict(cached), k)
    calls: list = []
    real = mrmr_mod.compute_pairs_mis
    monkeypatch.setattr(mrmr_mod, "compute_pairs_mis", lambda *_args, **kw: calls.append(1) or real(*_args, **kw))
    skipped = _run_floor(data, nbins, classes_y, dict(cached), k)
    assert calls == []
    assert list(skipped.items()) == list(with_sweep.items())
    assert len(skipped) == k + k * (k - 1) // 2


def test_a_missing_single_mi_keeps_the_sweep(monkeypatch):
    """An operand without its own MI keeps the sweep, which computes it."""
    import mlframe.feature_selection.filters.mrmr as mrmr_mod

    data, nbins, classes_y, cached, k = _sweep_case()
    del cached[(3,)]
    calls: list = []
    real = mrmr_mod.compute_pairs_mis
    monkeypatch.setattr(mrmr_mod, "compute_pairs_mis", lambda *_args, **kw: calls.append(1) or real(*_args, **kw))
    out = _run_floor(data, nbins, classes_y, cached, k)
    assert calls == [1] and (3,) in out


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-x", "--no-cov"])
