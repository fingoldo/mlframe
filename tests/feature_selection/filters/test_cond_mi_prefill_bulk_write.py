"""The batched conditional-MI prefill writes each selected variable's missing ``(candidate, z)`` values into the cache in one call: the same keys and values as one write per key, for a
typed dict and a plain dict, and the keys already cached are neither recomputed nor overwritten."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _evaluation_driver as ED
from mlframe.feature_selection.filters import _numba_utils_typed_containers as TC
from mlframe.feature_selection.filters._numba_utils import arr2str
from mlframe.feature_selection.filters.info_theory import shared as IT


@pytest.mark.parametrize("typed", [True, False])
def test_the_prefill_writes_every_missing_pair_once(monkeypatch, typed):
    """Candidates 0..5 against z in (7, 9), with ``(2, 7)`` cached: every other pair gets the stub's value, ``(2, 7)`` keeps its own, and the writes go through ``typed_set_many``."""
    calls, bulk = [], []

    def _dispatch(factors_data, cand_indices, y_index, z_index, factors_nbins, dtype, force):
        """A deterministic stand-in for the batched CMI: ``cand / 10 + z``, in float32 as a device kernel would hand back."""
        calls.append((int(z_index), [int(c) for c in cand_indices]))
        return (np.asarray(cand_indices) / 10.0 + z_index).astype(np.float32)

    orig_many = TC.typed_set_many

    def _many(cache, keys, values):
        """Record each bulk write."""
        bulk.append(len(keys))
        return orig_many(cache, keys, values)

    monkeypatch.setattr(IT, "conditional_mi_batched_dispatch", _dispatch)
    monkeypatch.setattr(ED, "typed_set_many", _many)
    monkeypatch.setenv("MLFRAME_MRMR_GPU_CMI", "1")
    cand = [0, 1, 2, 3, 4, 5]
    key = lambda c, z: arr2str(np.asarray([c], dtype=np.int64)) + "|" + arr2str(np.asarray([z], dtype=np.int32))  # the prefill's key format
    seed = {key(2, 7): 123.0}
    cache = TC.typed_dict_from(seed) if typed else dict(seed)
    workload = [(i, np.asarray([c], dtype=np.int64), 0) for i, c in enumerate(cand)]
    n = ED._prefill_cond_MIs_gpu(workload, np.asarray([10]), np.zeros((4, 11), dtype=np.int32), np.full(11, 3), [7, 9], cache, False, "fleuret", 1)
    got = TC.typed_to_dict(cache)
    want = {key(c, z): float(np.float32(c / 10.0 + z)) for c in cand for z in (7, 9)}
    want[key(2, 7)] = 123.0
    assert n == 11 and got == want
    assert calls == [(7, [0, 1, 3, 4, 5]), (9, cand)] and bulk == [5, 6]
