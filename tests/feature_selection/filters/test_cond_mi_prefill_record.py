"""The conditional-MI prefill with a record kept across rounds writes what the snapshot path writes, round by round, dispatches the same batches, and never overwrites a value
another path put in the cache (a seeded cache, a scalar-path write between rounds)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _cond_mi_prefill_record as R
from mlframe.feature_selection.filters import _evaluation_driver as ED
from mlframe.feature_selection.filters import _numba_utils_typed_containers as TC
from mlframe.feature_selection.filters._numba_utils import arr2str
from mlframe.feature_selection.filters.info_theory import shared as IT

N_COLS = 30


def _key(c: int, z: int) -> str:
    """The prefill's key of the pair ``(c, z)``."""
    return arr2str(np.asarray([c], dtype=np.int64)) + "|" + arr2str(np.asarray([z], dtype=np.int32))


def _rounds() -> "list[tuple[list[int], list[int]]]":
    """``(candidates, selected_vars)`` per round: a new z each round, a candidate set that shrinks, then one that brings back a candidate."""
    return [
        (list(range(10, 25)), [3]),
        (list(range(10, 24)), [3, 7]),
        (list(range(12, 24)), [3, 7, 1]),
        (list(range(10, 26)), [3, 7, 1, 28]),
    ]


def _run(monkeypatch, use_record: bool, typed: bool, between=None) -> "tuple[dict, list]":
    """Every round's prefill on one cache; ``between(round, cache)`` writes into the cache between rounds as another path would. The final cache and the dispatched batches."""
    calls: list = []

    def _dispatch(factors_data, cand_indices, y_index, z_index, factors_nbins, dtype, force):
        """``cand / 10 + z`` in float32, as a device kernel would hand back."""
        calls.append((int(z_index), [int(c) for c in cand_indices]))
        return (np.asarray(cand_indices) / 10.0 + z_index).astype(np.float32)

    monkeypatch.setattr(IT, "conditional_mi_batched_dispatch", _dispatch)
    monkeypatch.setenv("MLFRAME_MRMR_GPU_CMI", "1")
    seed = {_key(11, 3): -1.0, _key(13, 28): -2.0, "11_12|3": -3.0}  # a seeded cache: two order-1 pairs (one for a z selected only later) and a pair key
    cache = TC.typed_dict_from(seed) if typed else dict(seed)
    record: "dict | None" = {} if use_record else None
    data = np.zeros((4, N_COLS), dtype=np.int32)
    for r, (cands, sel) in enumerate(_rounds()):
        workload = [(i, np.asarray([c], dtype=np.int64), 0) for i, c in enumerate(cands)]
        ED._prefill_cond_MIs_gpu(workload, np.asarray([0]), data, np.full(N_COLS, 3), sel, cache, False, "fleuret", 1, record=record)
        if between is not None:
            between(r, cache)
    return TC.typed_to_dict(cache), calls


@pytest.mark.parametrize("typed", [True, False])
def test_the_record_path_writes_and_dispatches_what_the_snapshot_path_does(monkeypatch, typed):
    """Four rounds with a seeded cache: identical final cache and identical dispatched batches, the seeded values kept."""
    snap = _run(monkeypatch, use_record=False, typed=typed)
    rec = _run(monkeypatch, use_record=True, typed=typed)
    assert rec == snap
    assert rec[0][_key(11, 3)] == -1.0 and rec[0][_key(13, 28)] == -2.0


@pytest.mark.parametrize("typed", [True, False])
def test_a_write_by_another_path_between_rounds_is_kept(monkeypatch, typed):
    """A scalar-path value written between rounds for a pair the next round would miss is found (the key count changed, the record is rebuilt) and not overwritten."""

    def between(r: int, cache) -> None:
        """After round 1, another path fills ``(15, 1)`` before z = 1 is first prefilled."""
        if r == 1:
            TC.typed_set_many(cache, [_key(15, 1)], np.asarray([-9.0]))

    snap = _run(monkeypatch, use_record=False, typed=typed, between=between)
    rec = _run(monkeypatch, use_record=True, typed=typed, between=between)
    assert rec == snap and rec[0][_key(15, 1)] == -9.0


def test_rounds_after_the_first_do_not_list_the_keys(monkeypatch):
    """The keys are listed once, on the first round; later rounds read the masks (the point of the record)."""
    listed = []
    orig = R.typed_keys

    def _keys(cache):
        """Count each listing of the cache's keys."""
        listed.append(1)
        return orig(cache)

    monkeypatch.setattr(R, "typed_keys", _keys)
    _run(monkeypatch, use_record=True, typed=True)
    assert len(listed) == 1
