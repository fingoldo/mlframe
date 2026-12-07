"""A block of engineered columns whose batched CMI table does not fit the card is scored in halves, not column by column.

The device pass of the three-gate scorer builds a joint table of ``columns x Kx x Kyz`` cells; with a wide support it outgrew the card at 100000 rows (2.5 GB against a 2.58 GB cap) and the whole block fell
back to one launch set per column. Every column's CMI is independent of the others, so the halves give the same scores.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_batched_mi_blocks as blocks
from mlframe.feature_selection.filters import _mi_greedy_cmi_fe_steps as steps
from mlframe.feature_selection.filters import _orthogonal_three_gate_mi_fe as gate


class OutOfMemoryError(Exception):
    """Stands in for ``cupy.cuda.memory.OutOfMemoryError`` (the scorer tests the class name, so the module need not be imported)."""


def _fake_cmi(widest: int, calls: list):
    """A batched CMI that refuses blocks wider than ``widest`` columns and otherwise scores a column by its code sum."""

    def fake(mat, y_bin, z_joint):
        """The refusing stand-in for ``batched_cmi_gpu``."""
        calls.append(int(mat.shape[1]))
        if mat.shape[1] > widest:
            raise OutOfMemoryError("Out of memory allocating the joint table")
        return mat.sum(axis=0).astype(np.float64)

    return fake


def test_an_out_of_memory_block_is_scored_in_halves(monkeypatch):
    """Nine columns with a card that holds three: the halves are 4 + 5, then 2 + 2 and 2 + 3, and the scores equal the one-pass answer in column order."""
    monkeypatch.setattr(steps, "_cmi_gpu_enabled", lambda **_k: True)
    calls: list = []
    monkeypatch.setattr(blocks, "batched_cmi_gpu", _fake_cmi(3, calls))
    mat = np.random.default_rng(0).integers(0, 10, size=(50, 9)).astype(np.uint8)
    got = gate._cmi_gate_scores_batched(mat, np.zeros(50, dtype=np.int64), np.zeros(50, dtype=np.int64))
    assert got is not None
    assert np.array_equal(got, mat.sum(axis=0).astype(np.float64))
    assert calls[0] == 9 and max(calls[1:]) <= 5


def test_a_block_that_never_fits_still_falls_back_to_none(monkeypatch):
    """When even the quarters are refused the caller gets ``None`` and scores the columns one by one, as before."""
    monkeypatch.setattr(steps, "_cmi_gpu_enabled", lambda **_k: True)
    monkeypatch.setattr(blocks, "batched_cmi_gpu", _fake_cmi(1, []))
    mat = np.random.default_rng(1).integers(0, 10, size=(50, 8)).astype(np.uint8)
    assert gate._cmi_gate_scores_batched(mat, np.zeros(50, dtype=np.int64), np.zeros(50, dtype=np.int64)) is None


def test_the_swept_candidate_batch_crossover_routes_the_block_to_the_device_without_strict(monkeypatch):
    """With STRICT off but the candidate-batch crossover choosing the device, the block is scored in one batched pass; when it chooses the host the answer is ``None``."""
    monkeypatch.setattr(steps, "_cmi_gpu_enabled", lambda **_k: False)
    calls: list = []
    monkeypatch.setattr(blocks, "batched_cmi_gpu", _fake_cmi(100, calls))
    mat = np.random.default_rng(2).integers(0, 10, size=(50, 6)).astype(np.uint8)
    y = np.zeros(50, dtype=np.int64)
    monkeypatch.setattr(steps, "_cmi_candidate_batch_on_device", lambda **_k: True)
    got = gate._cmi_gate_scores_batched(mat, y, y)
    assert got is not None and calls == [6]
    monkeypatch.setattr(steps, "_cmi_candidate_batch_on_device", lambda **_k: False)
    assert gate._cmi_gate_scores_batched(mat, y, y) is None


@pytest.mark.parametrize("strict,swept", [(True, False), (False, True), (True, True), (False, False)])
def test_candidate_batch_gate_is_strict_or_the_swept_crossover(monkeypatch, strict, swept):
    """``_cmi_candidates_on_device`` is true when STRICT holds or the swept crossover chooses the device, and false only when both decline."""
    monkeypatch.setattr(steps, "_cmi_gpu_enabled", lambda **_k: strict)
    monkeypatch.setattr(steps, "_cmi_candidate_batch_on_device", lambda **_k: swept)
    assert steps._cmi_candidates_on_device(n=50000, p=100) is (strict or swept)
