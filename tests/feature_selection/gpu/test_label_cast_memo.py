"""A resident label vector is cast to int64 once while it lives: the batched CMI asks for the same cast call after call, and the memo hands back the first one; a new or freed vector is cast anew."""

from __future__ import annotations

import gc

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _fe_batched_mi as M


def test_the_cast_is_made_once_per_live_vector():
    """Repeated asks return the same int64 array; another vector, or an int64 one (returned as it is), does not hit the first entry."""
    M._LABEL_CASTS.clear()
    y = cp.asarray(np.array([0, 1, 1, 0, 2], dtype=np.int32))
    a = M._device_label_codes(cp, y, 5)
    b = M._device_label_codes(cp, y, 5)
    assert a.dtype == np.int64 and a.data.ptr == b.data.ptr and cp.asnumpy(a).tolist() == [0, 1, 1, 0, 2]  # the same device buffer (ravel makes a new view object)
    y2 = y.copy()
    assert M._device_label_codes(cp, y2, 5).data.ptr != a.data.ptr
    y64 = cp.asarray(np.arange(5, dtype=np.int64))
    assert M._device_label_codes(cp, y64, 5).data.ptr == y64.data.ptr


def test_a_freed_vector_leaves_the_memo():
    """Entries of dead vectors are dropped and never served to a new vector at a reused address."""
    M._LABEL_CASTS.clear()
    for i in range(M._LABEL_CASTS_MAX + 3):
        y = cp.asarray(np.full(7, i % 3, dtype=np.uint8))
        assert int(M._device_label_codes(cp, y, 7)[0]) == i % 3
        del y
        gc.collect()
    assert len(M._LABEL_CASTS) <= M._LABEL_CASTS_MAX


def test_the_batched_cmi_values_are_unchanged():
    """The CMI of resident int32 labels equals that of host labels."""
    r = np.random.default_rng(0)
    x = r.integers(0, 4, (2000, 3)).astype(np.int64)
    y = r.integers(0, 3, 2000).astype(np.int64)
    host = M.batched_cmi_gpu(x, y)
    dev = M.batched_cmi_gpu(x, cp.asarray(y.astype(np.int32)))
    np.testing.assert_array_equal(np.asarray(host), np.asarray(dev))


def test_a_host_label_hits_the_operand_memo_and_its_cast_is_kept(monkeypatch):
    """A 1-D host label goes into the code-operand memo as the same object (a ravel view was a new object per call, so the memo never hit): the second ask neither scans, hashes nor
    casts, and returns the first int64 array; a 2-D label still works through the ravel."""
    from mlframe.feature_selection.filters import _fe_resident_operands as R

    monkeypatch.setattr(R, "_CODE_OPERAND_MEMO", {})
    y = np.array([0, 1, 1, 0, 2, 2, 1], dtype=np.int64)
    a = M._device_label_codes(cp, y, 7)
    uploads = {"n": 0}
    real = R.resident_operand

    def _count(*args, **kwargs):
        """Count uploads past the identity memo."""
        uploads["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(R, "resident_operand", _count)
    b = M._device_label_codes(cp, y, 7)
    c = M._device_label_codes(cp, y, 7)
    assert uploads["n"] == 0
    assert a.dtype == np.int64 and b.data.ptr == c.data.ptr and cp.asnumpy(c).tolist() == y.tolist()
    assert cp.asnumpy(M._device_label_codes(cp, y[:, None], 7)).tolist() == y.tolist()


def test_without_keep_wide_a_miss_entry_holds_no_cast():
    """A caller that does not ask to keep the cast gets a fresh one each hit: the entry stays without it."""
    from mlframe.feature_selection.filters import _fe_resident_operands as R

    codes = np.array([3, 1, 2, 3], dtype=np.int64)
    first = R.resident_code_operand(codes, "test_role_no_wide")
    second = R.resident_code_operand(codes, "test_role_no_wide")
    assert first.dtype == np.int64 and second.dtype == np.int64
    assert first.data.ptr != second.data.ptr
    assert R._CODE_OPERAND_MEMO[("test_role_no_wide", id(codes))][3] is None
