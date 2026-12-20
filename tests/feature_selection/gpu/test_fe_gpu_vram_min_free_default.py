"""The free-VRAM floor of the FE device gate defaults to its documented constant."""

from __future__ import annotations

import mlframe.feature_selection.filters._fe_gpu_vram as vram


def test_min_free_mb_default_matches_constant(monkeypatch):
    """With the variable unset the floor is ``_DEFAULT_MIN_FREE_MB`` (0), and the variable overrides it."""
    monkeypatch.delenv("MLFRAME_FE_GPU_MIN_FREE_MB", raising=False)
    assert vram._min_free_mb() == vram._DEFAULT_MIN_FREE_MB == 0
    monkeypatch.setenv("MLFRAME_FE_GPU_MIN_FREE_MB", "512")
    assert vram._min_free_mb() == 512
