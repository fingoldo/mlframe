"""The candidates of several sources go through one launch and give the p-values of the per-source calls."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _added_information_gpu as A


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        cp.zeros(1)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="needs a CUDA device")


def _data(seed=0, n=8000):
    """Three sources of 3, 5 and 9 levels, 4 candidates each, a binary target tied to the first source and candidates."""
    rng = np.random.default_rng(seed)
    sources = [rng.integers(0, b, n).astype(np.int64) for b in (3, 5, 9)]
    y = ((sources[0] + rng.integers(0, 2, n)) % 2).astype(np.int64)
    groups = []
    for s in sources:
        cands = [((s * (k + 1) + rng.integers(0, 3, n)) % (6 + k)).astype(np.int64) for k in range(4)]
        groups.append((cands, s, None))
    return groups, y


def test_multi_source_g_equals_the_per_source_launches():
    """The G statistics of the stacked sources equal those of one launch per source."""
    groups, y = _data()
    from mlframe.feature_selection.filters._added_information_gate import _dense_codes

    t, by = _dense_codes(y)
    want, cand_rows, bcs, sidx, s_rows, bsa = [], [], [], [], [], []
    for gi, (cands, s, _d) in enumerate(groups):
        sd, bs = _dense_codes(s)
        s_rows.append(sd)
        bsa.append(bs)
        dense = [_dense_codes(c) for c in cands]
        cm = np.stack([d[0] for d in dense]).astype(np.int8)
        bc = np.array([d[1] for d in dense], dtype=np.int64)
        want.append(A.g_statistics_gpu(cm, bc, sd, bs, t, by))
        cand_rows.append(cm)
        bcs.append(bc)
        sidx.extend([gi] * len(cands))
    got = A.g_statistics_multi_gpu(np.concatenate(cand_rows), np.concatenate(bcs), np.array(sidx), np.stack(s_rows), np.array(bsa), t, by)
    np.testing.assert_allclose(got, np.concatenate(want), rtol=1e-9)


def test_p_values_equal_the_per_source_p_values(monkeypatch):
    """``added_information_p_multi`` equals ``added_information_p_many`` group by group."""
    monkeypatch.setattr(A, "added_device_chosen", lambda n, k, **_k: True)
    groups, y = _data(seed=1)
    got = A.added_information_p_multi(groups, y)
    for (cands, s, sd), ps in zip(groups, got):
        want = A.added_information_p_many(cands, s, y, source_dense=sd)
        np.testing.assert_allclose(np.asarray(ps, dtype=float), np.asarray(want, dtype=float), rtol=1e-9, equal_nan=True)
