"""The batched permutation-null admission gives every pair the verdict the per-pair path gives it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")

from mlframe.feature_selection.filters._mrmr_fe_step._pair_admission_batch import batched_perm_null_admissions
from mlframe.feature_selection.filters._mrmr_fe_step._step_pairs_rank import _pair_perm_null_admission


def _setup(n=24000, p=7, seed=3):
    """Binned columns, two of them carrying a joint signal with y, and every pair marked as failing prevalence but clearing max-T."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 10, (n, p)).astype(np.int64)
    y = np.where(rng.random(n) < 0.8, (data[:, 0] + data[:, 5]) % 2, rng.integers(0, 2, n)).astype(np.int64)  # (0, 5) carries a parity signal
    data[:, 2] = np.clip(data[:, 0] + rng.integers(-1, 2, n), 0, 9)
    mis = {(j,): float(rng.random()) * 0.01 for j in range(p)}
    mis[(0,)] = 0.05  # 0 anchors its pairs, so (0, 5) asks CMI(5; y | 0), which is large
    pairs = [(a, b) for a in range(p) for b in range(a + 1, p)]
    gate = {pk: (False, True, False, 1.05, 0.0) for pk in pairs}
    gate[(0, 1)] = (True, True, False, 1.05, 0.0)  # passes prevalence: not eligible
    gate[(3, 4)] = (False, False, False, 1.05, 0.0)  # misses max-T: not eligible
    return data, y, mis, gate


def test_batched_verdicts_equal_the_per_pair_verdicts():
    """Same admitted set as calling ``_pair_perm_null_admission`` pair by pair (analytic null regime, 24000 rows)."""
    data, y, mis, gate = _setup()
    est = SimpleNamespace(fe_pair_perm_null_admission_enable=True, random_seed=0, fe_pair_perm_null_excess_frac=0.05)
    batched = batched_perm_null_admissions(est, gate, mis, data, y)
    eligible = [pk for pk, st in gate.items() if not st[0] and st[1]]
    assert set(batched) == set(eligible)
    est._pair_perm_admit_cache = None
    for pk in eligible:
        single = _pair_perm_null_admission(est, False, True, pk, mis, data, y, False, 0, False)
        assert batched[pk] == single, pk
    assert any(batched.values()) and not all(batched.values())


def test_disabled_or_small_samples_fall_back_to_the_per_pair_path():
    """Admission off, or fewer rows than the analytic-null threshold: no batched verdicts."""
    data, y, mis, gate = _setup()
    assert batched_perm_null_admissions(SimpleNamespace(fe_pair_perm_null_admission_enable=False), gate, mis, data, y) == {}
    small, ys, mis_s, gate_s = _setup(n=3000)
    assert batched_perm_null_admissions(SimpleNamespace(fe_pair_perm_null_admission_enable=True, random_seed=0), gate_s, mis_s, small, ys) == {}


def test_batched_asymmetric_relaxation_gives_the_gate_the_same_state():
    """For every pair, the prevalence gate returns the same state whether the asymmetric-synergy relaxation was decided by the batched pre-pass or inline."""
    from mlframe.feature_selection.filters._mrmr_fe_step._pair_admission_batch import batched_asymmetric_relax_verdicts
    from mlframe.feature_selection.filters._mrmr_fe_step._step_pairs_rank import _resolve_pair_prevalence_gate

    data, y, mis, _gate = _setup()
    est = SimpleNamespace(random_seed=0)
    synergy = {5, 6}
    kwargs = dict(
        self=est, data=data, classes_y=y, _pair_resident=False, _pair_mm_bias={}, _pair_maxt_floor=0.0, _synergy_added_idx=synergy,
        fe_min_pair_mi_prevalence=1.05, _synergy_prev_resolved=1.5, _prevalence_debias_auto=False,
    )
    pairs = [(a, b) for a in range(7) for b in range(a + 1, 7)]
    relax = batched_asymmetric_relax_verdicts(est, pairs, synergy, data, y)
    asym = [pk for pk in pairs if (pk[0] in synergy) != (pk[1] in synergy)]
    assert set(relax) == set(asym)
    assert any(relax.values()) and not all(relax.values())
    for pk in pairs:
        pair_mi = 0.02
        ies = mis[(pk[0],)] + mis[(pk[1],)]
        inline = _resolve_pair_prevalence_gate(pk, pair_mi, ies, **kwargs)
        batched = _resolve_pair_prevalence_gate(pk, pair_mi, ies, **kwargs, relax_verdicts=relax)
        assert inline == batched, pk


def test_resident_codes_upload_only_the_requested_columns():
    """The column view gathers the requested full-matrix column numbers (a list and a single column) from the narrow upload, and only those columns are on the device."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._mrmr_fe_step._pair_admission_batch import _resident_codes

    data = (np.arange(60 * 9, dtype=np.int64).reshape(60, 9) % 7).astype(np.uint8)
    view = _resident_codes(data, 2, [7, 2, 7, 5])
    assert view.dev.shape == (30, 3)
    np.testing.assert_array_equal(cp.asnumpy(view[:, [5, 2]]), data[::2][:, [5, 2]])
    np.testing.assert_array_equal(cp.asnumpy(view[:, 7]), data[::2][:, 7])


def _reference_groups(pairs, synergy_added_idx):
    """The per-pair loop ``_asymmetric_groups`` replaced."""
    groups: dict = {}
    for pair in pairs:
        i0, i1 = pair[0], pair[1]
        b0, b1 = i0 in synergy_added_idx, i1 in synergy_added_idx
        if b0 == b1:
            continue
        boot, partner = (i0, i1) if b0 else (i1, i0)
        groups.setdefault(int(partner), []).append((pair, int(boot)))
    return groups


def test_asymmetric_groups_equal_the_per_pair_loop_in_order():
    """Same partners in the same first-seen order, each with the same (pair, boot) members in pair order; both operand orders of a pair, a bootstrap id above every pair operand, no asymmetric pair."""
    import numpy as np

    from mlframe.feature_selection.filters._mrmr_fe_step._pair_admission_batch import _asymmetric_groups

    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 300, 5000), rng.integers(0, 300, 5000)
    pairs = [(int(x), int(y)) for x, y in zip(a, b) if x != y]
    syn = {int(v) for v in rng.choice(300, 40, replace=False)} | {10_000}
    got = _asymmetric_groups(pairs, syn)
    want = _reference_groups(pairs, syn)
    assert want and list(got) == list(want) and got == want
    assert _asymmetric_groups([(1, 2), (3, 4)], {1, 2, 3, 4}) == {} == _reference_groups([(1, 2), (3, 4)], {1, 2, 3, 4})
    assert _asymmetric_groups([], {1}) == {}


def test_checked_pair_codes_equal_tuple_membership():
    """``_in_checked_pairs`` equals ``k in checked_pairs`` per candidate: plain and numpy integer pairs, reversed pairs (not a match), 3-tuples (ignored), and float / bool elements that equal an
    integer pair (the membership test decides them)."""
    import itertools

    import numpy as np

    from mlframe.feature_selection.filters._mrmr_fe_step._step_pairs_rank import _in_checked_pairs

    rng = np.random.default_rng(4)
    keys = list(dict.fromkeys((int(a), int(b)) for a, b in zip(rng.integers(0, 50, 3000), rng.integers(0, 50, 3000))))
    arr = np.fromiter(itertools.chain.from_iterable(keys), dtype=np.int64, count=2 * len(keys)).reshape(-1, 2)
    base = set(keys[::7]) | {(np.int64(a), np.int64(b)) for a, b in keys[1::11]} | {(b, a) for a, b in keys[2::13]} | {(1, 2, 3), (500, 600)}
    for checked in (base, base | {(1.0, float(keys[3][1]))}, base | {(True, keys[4][1])}, {(1, 2, 3)}, {(10**12, 1)}):
        want = np.fromiter((k in checked for k in keys), dtype=bool, count=len(keys))
        got = _in_checked_pairs(arr, keys, checked)
        assert want.any() or checked in ({(1, 2, 3)}, {(10**12, 1)})
        np.testing.assert_array_equal(got, want)
