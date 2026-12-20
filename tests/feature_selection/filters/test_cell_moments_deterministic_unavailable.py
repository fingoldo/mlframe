"""A missing toolkit pins the deterministic cell-moment kernels as unavailable instead of recompiling on every call."""

from mlframe.feature_selection.filters import _cell_moments_kernel as cmk


def test_import_error_is_pinned(monkeypatch) -> None:
    """After one ImportError from the compiler the second call does not build the kernels again."""
    monkeypatch.setattr(cmk, "_DET_KERNELS", None)
    monkeypatch.setattr(cmk, "_DET_UNAVAILABLE", False)
    calls: list = []

    class FakeCp:
        """cupy stand-in whose kernel compilation reports a missing toolkit."""

        @staticmethod
        def RawKernel(src, name):
            """Count the build attempt and fail like a host without nvrtc."""
            calls.append(name)
            raise ImportError("no nvrtc")

    assert cmk._det_kernels(FakeCp) is None
    n_first = len(calls)
    assert n_first > 0
    assert cmk._det_kernels(FakeCp) is None
    assert len(calls) == n_first
