"""The family gate's level counts and their maximum come from one launch (``colmax_rows_cap``; the ``colmax_multi`` + reduction route is kept behind ``MLFRAME_COLMAX_CAP=0``).

The maximum is an integer, so both routes give the same cap, the same per-column counts and the same applicability; the workspace the kernel folds into is back at zero after
every call, so repeated families on one stream read their own maximum.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _family_maxt_gate_device as D


def _family(route: str, devs: list, y: np.ndarray, monkeypatch) -> tuple:
    """``(cap, n_x)`` of a family built on ``route`` (``"1"`` the one-launch kernel, ``"0"`` the kept route), or the error type it raised."""
    from mlframe.feature_selection.filters import _zeroed_workspace as W

    monkeypatch.setenv("MLFRAME_COLMAX_CAP", route)
    taken = []
    real = W.zeroed_workspace

    def spy(cp_, name, size, dtype):
        """The real workspace, recording which kernel family took it."""
        taken.append(name)
        return real(cp_, name, size, dtype)

    monkeypatch.setattr(W, "zeroed_workspace", spy)
    try:
        fam = D._FamilyOnDevice(cp, devs, y, 2)
    except (D._NotApplicableError, D._TooBigError) as exc:
        return type(exc).__name__, None
    finally:
        assert taken.count("colmax_rows_cap") == (1 if route == "1" else 0)  # the one-launch kernel ran exactly on its route
    return fam.cap, cp.asnumpy(fam.n_x)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("widths", [[3], [5, 1, 7], [400, 300, 600]])
def test_one_launch_cap_equals_the_reduction(dtype, widths, monkeypatch):
    """Batches of several widths (more columns than one block holds in the last case): the cap and the per-column level counts equal the kept route's, call after call."""
    rng = np.random.default_rng(len(widths) * 7 + np.dtype(dtype).itemsize)
    n = 3000
    y = rng.integers(0, 2, n).astype(np.int64)
    for top in (4, 11, 2, 9):  # a falling then rising maximum: a workspace left dirty by one call would raise the next call's cap
        devs = [cp.asarray(rng.integers(0, top, (n, w)).astype(dtype)) for w in widths]
        new, old = _family("1", devs, y, monkeypatch), _family("0", devs, y, monkeypatch)
        assert new[0] == old[0] == top
        assert np.array_equal(new[1], old[1])


def test_negative_codes_are_refused_alike(monkeypatch):
    """A family whose codes are all negative has a cap below 1 on both routes, so both refuse it; the next family reads its own cap again."""
    n = 1000
    y = np.zeros(n, dtype=np.int64)
    neg = [cp.full((n, 4), -3, dtype=cp.int16)]
    assert _family("1", neg, y, monkeypatch) == _family("0", neg, y, monkeypatch) == ("_NotApplicableError", None)
    ok = [cp.asarray(np.arange(n * 4).reshape(n, 4) % 5).astype(cp.int16)]
    assert _family("1", ok, y, monkeypatch)[0] == _family("0", ok, y, monkeypatch)[0] == 5


def _layouts(n: int, rng: np.random.Generator) -> dict:
    """Batch layouts of int8 codes 0..12: contiguous, column slices of a wider matrix (row stride above the width), and contiguous at an odd byte offset."""
    big = cp.asarray(rng.integers(0, 13, (n, 60)).astype(np.int8))
    flat = cp.asarray(rng.integers(0, 13, n * 5 + 1).astype(np.int8))
    return {
        "contiguous": ([cp.ascontiguousarray(big[:, i : i + w]) for i, w in ((0, 4), (4, 7), (11, 3))], "colmax_rows_cap_vec"),
        "strided": ([big[:, 10 * i : 10 * i + 5] for i in range(6)], "colmax_rows_cap"),
        "odd offset": ([flat[1:].reshape(n, 5)], "colmax_rows_cap"),
    }


@pytest.mark.parametrize("layout", ["contiguous", "strided", "odd offset"])
@pytest.mark.parametrize("n", [1, 7, 4099, 100003])
def test_layouts_take_their_kernel_and_equal_the_reduction(layout, n, monkeypatch):
    """Each layout runs its kernel (the word kernel only for contiguous word-aligned batches) and gives the kept route's cap and level counts, row counts that are not a
    multiple of 4 included (the codes past the last whole word)."""
    rng = np.random.default_rng(n)
    parts, want_kernel = _layouts(n, rng)[layout]
    y = rng.integers(0, 2, n).astype(np.int64)
    ran = []
    real = D.block_size_for

    def spy(fn, **kw):
        """The real block-size choice, recording the kernel it was asked for."""
        ran.append(getattr(fn, "name", None))
        return real(fn, **kw)

    monkeypatch.setattr(D, "block_size_for", spy)
    new = _family("1", parts, y, monkeypatch)
    assert want_kernel in ran
    monkeypatch.setattr(D, "block_size_for", real)
    old = _family("0", parts, y, monkeypatch)
    assert new[0] == old[0]
    assert (new[1] is None and old[1] is None) or np.array_equal(new[1], old[1])
