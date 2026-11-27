"""``_prefill_cached_pair_mis`` writes the keys, values and count of the per-pair loop it replaced."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step._step_pairmi import _prefill_cached_pair_mis


def _loop(a, b, mi, cm, cc):
    """The reference loop."""
    written = 0
    for i in range(int(a.shape[0])):
        key = tuple(sorted((int(a[i]), int(b[i]))))
        if key not in cc and key not in cm:
            cm[key] = float(mi[i])
            written += 1
    return written


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_equals_the_loop(dtype):
    """Unordered pairs, repeated pairs inside the batch, pairs already cached in either dict."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 30, 2000).astype(np.int64)
    b = rng.integers(0, 30, 2000).astype(np.int64)
    keep = a != b
    a, b = a[keep], b[keep]
    mi = rng.uniform(0, 1, a.shape[0]).astype(dtype)
    pre_cm = {(1, 2): 0.5, (3, 7): 0.1}
    pre_cc = {(4, 9): 0.2}
    cm1, cc1 = dict(pre_cm), dict(pre_cc)
    cm2, cc2 = dict(pre_cm), dict(pre_cc)
    assert _prefill_cached_pair_mis(a, b, mi, cm1, cc1) == _loop(a, b, mi, cm2, cc2)
    assert list(cm1.items()) == list(cm2.items()) and cc1 == cc2
