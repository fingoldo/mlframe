"""The resident-operand cache grows past its usual entry count only while the card keeps room, and says so when it cannot."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_placement_ledger as ledger
from mlframe.feature_selection.filters import _fe_resident_operands as R


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no driver: skipped
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="no CUDA device")


def _reset(monkeypatch, entries: int) -> None:
    """Empty the cache and set the usual entry count."""
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0
    R._BIGGEST_SEEN[0] = 0
    ledger.reset()
    monkeypatch.setattr(R, "_MAX_ENTRIES", entries)
    monkeypatch.setattr(R, "_resident_bytes_budget", lambda _cp: 10**9)


def test_cache_grows_past_the_usual_count_while_the_card_has_room(monkeypatch):
    """With room on the card, six operands stay resident under a usual count of three, and none is uploaded twice."""
    _reset(monkeypatch, 3)
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: True)
    arrays = [np.full(1000, float(i)) for i in range(6)]
    got = [R.resident_operand(a, ("g", i)) for i, a in enumerate(arrays)]
    assert len(R._FE_RESIDENT_OPERANDS) == 6
    assert all(R.resident_operand(a, ("g", i)) is got[i] for i, a in enumerate(arrays))
    assert ("resident_operands", "evicted") not in ledger.snapshot()
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0


def test_cache_holds_the_usual_count_and_warns_when_the_card_has_no_room(monkeypatch, caplog):
    """Without room the table stays at the usual count, the coldest go first, and the refused growth is logged as a warning."""
    _reset(monkeypatch, 3)
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: False)
    with caplog.at_level("WARNING", logger=ledger.logger.name):
        for i in range(6):
            R.resident_operand(np.full(1000, float(i)), ("n", i))
    assert len(R._FE_RESIDENT_OPERANDS) == 3
    assert ledger.snapshot()[("resident_operands", "refused")][0] == 3
    assert any("refused" in r.getMessage() for r in caplog.records)
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0


def test_growth_probe_keeps_the_reserve(monkeypatch):
    """The growth check asks the card for the operand plus a reserve of an eighth of the device: a card without that much free above its cushion refuses."""
    seen = []

    def probe(bytes_needed=0, **kw):
        """Record what the check asked for and refuse."""
        seen.append((bytes_needed, kw))
        return False

    monkeypatch.setattr("mlframe.feature_selection.filters._fe_gpu_vram.fe_gpu_has_vram_cushion", probe)
    total = int(cp.cuda.Device().mem_info[1])
    assert R._may_grow(cp, 4096) is False
    assert seen and seen[0][0] == 4096 + total // 8 and seen[0][1].get("sizing") is True


def test_resident_if_room_serves_one_device_copy_to_two_consumers(monkeypatch):
    """Two consumers of the same host byte matrix get one device array while the card has the reserve, and the bytes are the host's."""
    _reset(monkeypatch, 192)
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: True)
    host = np.random.default_rng(0).integers(0, 200, (6, 4096)).astype(np.uint8)
    a = R.resident_if_room(host, "t")
    b = R.resident_if_room(host.copy(), "t")
    assert a is b
    np.testing.assert_array_equal(cp.asnumpy(a), host)
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0


def test_resident_if_room_uploads_for_the_caller_alone_without_room(monkeypatch):
    """Without the reserve each call uploads its own copy, nothing stays in the cache, and the refusal is in the ledger."""
    _reset(monkeypatch, 192)
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: False)
    host = np.arange(6 * 4096, dtype=np.int64).astype(np.uint8).reshape(6, 4096)
    a = R.resident_if_room(host, "t")
    b = R.resident_if_room(host, "t")
    assert a is not b and not R._FE_RESIDENT_OPERANDS
    np.testing.assert_array_equal(cp.asnumpy(b), host)
    assert ledger.snapshot()[("resident_operands", "refused")][0] == 2


def test_resident_if_room_asks_for_a_quarter_of_the_device_as_reserve(monkeypatch):
    """Keeping a whole code matrix for a second consumer needs a quarter of the device free above the cushion, twice the reserve of an operand past the usual count."""
    _reset(monkeypatch, 192)
    seen = []

    def probe(bytes_needed=0, **kw):
        """Record the ask and refuse."""
        seen.append(bytes_needed)
        return False

    monkeypatch.setattr("mlframe.feature_selection.filters._fe_gpu_vram.fe_gpu_has_vram_cushion", probe)
    host = np.zeros((4, 4096), dtype=np.uint8)
    R.resident_if_room(host, "t")
    assert seen == [host.nbytes + int(cp.cuda.Device().mem_info[1]) // 4]


def test_pair_admission_columns_come_from_the_resident_whole_matrix(monkeypatch):
    """With room, the admission pass reads its columns from the resident whole byte matrix (the pair-MI kernel's upload is the same array); they equal the host columns, with and without a row stride."""
    from mlframe.feature_selection.filters._mrmr_fe_step import _pair_admission_batch as P

    _reset(monkeypatch, 192)
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: True)
    data = np.random.default_rng(1).integers(0, 9, (3000, 12)).astype(np.int8)
    for stride in (1, 3):
        view = P._resident_codes(data, stride, [7, 2, 7, 11])
        got = cp.asnumpy(view[:, [2, 7]])
        np.testing.assert_array_equal(got, data[::stride][:, [2, 7]])
        np.testing.assert_array_equal(cp.asnumpy(view[:, 11]), data[::stride][:, 11])
    assert any(v.shape == data.shape for v in R._FE_RESIDENT_OPERANDS.values())
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0


def test_padded_columns_are_built_on_the_device_from_the_resident_row_major_matrix(monkeypatch):
    """With the row-major code matrix resident, the column-major padded form is derived on the card (equal to the host gather, nothing uploaded for it); without it the bytes are uploaded as before."""
    from mlframe.feature_selection.filters._column_gather import gather_columns_cm
    from mlframe.feature_selection.filters._pair_mi_perm_cuda_bin import ROW_ALIGN, _padded_columns_on_device

    _reset(monkeypatch, 192)
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: True)
    data = np.random.default_rng(2).integers(0, 9, (3001, 40)).astype(np.int8)
    columns = np.array([3, 0, 39, 17, 17, 5], dtype=np.int64)
    padded = gather_columns_cm(data, columns, pad_to=ROW_ALIGN)
    assert _padded_columns_on_device(cp, data, columns, int(padded.shape[1])) is None  # not resident: nothing to derive from
    R.resident_if_room(data, "pair_codes")
    got = R.resident_if_room(padded, "padded_code_bytes", derive=lambda: _padded_columns_on_device(cp, data, columns, int(padded.shape[1])))
    np.testing.assert_array_equal(cp.asnumpy(got), padded)
    assert ledger.snapshot()[("resident_operands", "derived_on_device")][0] == 1
    assert R.resident_if_room(padded, "padded_code_bytes") is got  # the second consumer of the bytes (the conditional max-T gate) is served from the cache
    assert ledger.snapshot()[("resident_operands", "derived_on_device")][0] == 1
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0


def test_a_low_value_repeat_needs_half_the_device_free_and_never_warns(monkeypatch, caplog):
    """A low-value repeat asks for half of the device as reserve (twice a whole code matrix's quarter); when the card has less it is uploaded for the caller alone and counted as ``skipped_low_value``, which is not a warning."""
    _reset(monkeypatch, 192)
    seen = []

    def probe(bytes_needed=0, **kw):
        """Record the ask and refuse."""
        seen.append(bytes_needed)
        return False

    monkeypatch.setattr("mlframe.feature_selection.filters._fe_gpu_vram.fe_gpu_has_vram_cushion", probe)
    host = np.zeros((4, 4096), dtype=np.uint8)
    with caplog.at_level("WARNING", logger=ledger.logger.name):
        a = R.resident_if_room(host, "t", low_value=True)
        b = R.resident_if_room(host, "t", low_value=True)
    assert seen == [host.nbytes + int(cp.cuda.Device().mem_info[1]) // 2] * 2
    assert a is not b and not R._FE_RESIDENT_OPERANDS
    assert ledger.snapshot()[("resident_operands", "skipped_low_value")][0] == 2
    assert ("resident_operands", "refused") not in ledger.snapshot() and not caplog.records


def test_a_low_value_repeat_is_shared_when_the_card_has_plenty_of_room(monkeypatch):
    """With the reserve free, two readers of the same low-value block get one device array."""
    _reset(monkeypatch, 192)
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: True)
    host = np.random.default_rng(5).integers(0, 9, (4, 4096)).astype(np.int8)
    assert R.resident_if_room(host, "t", low_value=True) is R.resident_if_room(host.copy(), "t", low_value=True)
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0
