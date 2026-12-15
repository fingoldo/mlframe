"""``_resolve_pending_blocks`` packs every block's flags, MI and scores with one concatenate and reads them once: the records are those of the per-block packing."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _orthogonal_routing_device as mod


def _pending(rng, use_corr):
    """Three blocks of different widths, float32 MI and double scores, some cells unusable, some scores -1 (degenerate)."""
    pending = []
    for blk, w in enumerate((5, 1, 9)):
        usable = cp.asarray(rng.random(w) > 0.3)
        mi = cp.asarray(rng.random(w).astype(np.float32))
        ac = cp.asarray(np.where(rng.random(w) > 0.8, -1.0, rng.random(w)))
        meta = [(j % 2, "b", (1, 2, 3)[j % 3]) for j in range(w)]
        entries = [(f"c{blk}a", "id", None), (f"c{blk}b", "log", None)]
        pending.append((blk * 10, blk % 2, meta, entries, usable, mi, ac if use_corr else None))
    return pending


def _reference(pending, use_corr, bases, degrees):
    """The per-block reading: every value taken from its own arrays."""
    deg_index = {int(d): i for i, d in enumerate(degrees)}
    out = []
    for first, bi, meta, entries, u, m, a in pending:
        u, m = cp.asnumpy(u), cp.asnumpy(m).astype(np.float64)
        s = np.where(cp.asnumpy(a) < 0, 0.0, cp.asnumpy(a)) if use_corr else m
        for j in np.flatnonzero(u):
            ci, _b, d = meta[j]
            col, pt, _ = entries[ci]
            out.append((first + ci, bi, deg_index[int(d)], col, pt, bases[bi], int(d), float(m[j]), float(s[j])))
    return out


@pytest.mark.parametrize("use_corr", [False, True])
def test_records_equal_the_per_block_reading(use_corr):
    """Same records, in the same order, with and without the correlation scores."""
    pending = _pending(np.random.default_rng(int(use_corr)), use_corr)
    bases, degrees = ("hermite", "legendre"), (1, 2, 3)
    records = []
    mod._resolve_pending_blocks(cp, pending, use_corr, bases, degrees, records)
    assert records == _reference(pending, use_corr, bases, degrees)
    assert records  # some cell is usable


def test_one_concatenate(monkeypatch):
    """One concatenate builds the read buffer."""
    calls = []
    real = cp.concatenate

    def spy(*a, **k):
        """Count the concatenates."""
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(cp, "concatenate", spy)
    mod._resolve_pending_blocks(cp, _pending(np.random.default_rng(5), True), True, ("h", "l"), (1, 2, 3), [])
    assert len(calls) == 1
