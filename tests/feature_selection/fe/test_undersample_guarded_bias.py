"""The vectorised under-sample guard of the prevalence auto-debias equals the per-pair loop it replaced."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step._step_pairmi import _undersample_guarded_bias


def _reference(bias, n, ky, min_rpc):
    """The per-pair loop the helper replaced."""
    out = []
    for b in bias:
        b = float(b)
        if b > 0.0 and ky > 1:
            kj = 1.0 + (b * 2.0 * n) / float(ky - 1)
            rpc = n / max(1.0, kj * ky)
            if rpc < min_rpc:
                b = 0.0
        out.append(b)
    return np.array(out)


@pytest.mark.parametrize("n,ky,min_rpc", [(2500, 2, 5.0), (8000, 3, 5.0), (100000, 2, 5.0), (300, 5, 5.0), (8000, 1, 5.0)])
def test_equals_the_per_pair_loop(n, ky, min_rpc):
    """Random biases (zero, positive, some huge) give the loop's values, ties at the threshold included."""
    rng = np.random.default_rng(0)
    bias = np.concatenate([np.zeros(5), rng.random(200) * 0.05, rng.random(20) * 2.0, [-0.1]])
    assert np.array_equal(_undersample_guarded_bias(bias, n, ky, min_rpc), _reference(bias, n, ky, min_rpc))


def test_an_under_sampled_pair_gets_zero_and_a_filled_one_keeps_its_bias():
    """Teeth: with 100 rows and a large bias the joint is under-sampled (bias 0); a small bias on 100000 rows is kept."""
    assert _undersample_guarded_bias(np.array([0.5]), 100, 2, 5.0)[0] == 0.0
    assert _undersample_guarded_bias(np.array([0.001]), 100000, 2, 5.0)[0] == 0.001
