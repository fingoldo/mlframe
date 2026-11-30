"""The resident external-validation path sizes its batch by the card, not by the host RAM budget (one gate dispatch per pair instead of 9-18)."""

import pytest

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_emit_extval as EX


def test_no_device_path_keeps_the_host_budget_chunk():
    """Without registry op codes or with the strict-resident path off the helper returns 0 (the caller keeps the host chunk)."""
    assert EX._device_extval_chunk(1000, 100, 9, None, lambda: True) == 0
    assert EX._device_extval_chunk(1000, 100, 9, object(), lambda: False) == 0
    assert EX._device_extval_chunk(1000, 0, 9, object(), lambda: True) == 0


def test_the_whole_factor_set_when_the_card_has_room(monkeypatch):
    """A card with room takes every external factor in one batch."""
    monkeypatch.setattr("mlframe.feature_selection.filters._fe_gpu_vram.fe_gpu_has_vram_cushion", lambda nbytes, **k: True)
    assert EX._device_extval_chunk(100000, 106, 9, object(), lambda: True) == 106


@pytest.mark.parametrize("budget_cells, expected", [(100000 * 9 * 24 * 106, 106), (100000 * 9 * 24 * 60, 53), (100000 * 9 * 24 * 7, 6)])
def test_the_chunk_halves_until_it_fits(monkeypatch, budget_cells, expected):
    """The chunk is the largest halving of the factor count whose ~24 bytes a cell fit the free VRAM."""
    monkeypatch.setattr("mlframe.feature_selection.filters._fe_gpu_vram.fe_gpu_has_vram_cushion", lambda nbytes, **k: nbytes <= budget_cells)
    assert EX._device_extval_chunk(100000, 106, 9, object(), lambda: True) == expected
