"""Bounded zstd size errors for undeclared frames and the unknown Hypothesis profile warning."""

import pytest

zstd = pytest.importorskip("zstandard")


def test_undeclared_size_frame_over_limit_raises_size_error(monkeypatch):
    """A frame without a content size that exceeds the ceiling raises DecompressedSizeError."""
    from mlframe.training import _bounded_zstd as bz

    frame = zstd.ZstdCompressor(write_content_size=False).compress(b"a" * 100_000)
    monkeypatch.setattr(bz, "max_decompressed_bytes", lambda: 1000)
    with pytest.raises(bz.DecompressedSizeError):
        bz.decompress_bounded(frame)


def test_unknown_hypothesis_profile_warns(monkeypatch):
    """An unknown MLFRAME_HYP_PROFILE warns and returns None."""
    pytest.importorskip("hypothesis")
    from mlframe.testing import parametric

    monkeypatch.setenv("MLFRAME_HYP_PROFILE", "mlframe-nightlyy")
    with pytest.warns(RuntimeWarning, match="mlframe-nightlyy"):
        assert parametric.load_selected_profile() is None
