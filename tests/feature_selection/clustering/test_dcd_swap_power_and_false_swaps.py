"""The DCD swap fires on a cluster of noisy copies at every sample size (power) and not on noise or on a cluster whose copies are mostly noise (false swaps).

The gate used to compare the plug-in relevances of the aggregate and the anchor as points: a gap smaller than the sampling error at a few thousand rows made it a coin flip (three of six seeds at 4000 rows). It now
asks whether the aggregate is significantly worse than the anchor (paired jackknife standard error, one-sided at the swap level), and the cluster tolerance is calibrated on the data (``dcd_tau_cluster='auto'``),
since a fixed tolerance on SU moves with the bin count the fit uses at each size (SU of a noisy pair 0.478 at 1500 rows, 0.395 at 30000)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")


def _frame(n: int, seed: int, kind: str):
    """``kind='dups'``: three noisy copies of a latent plus a strong column; ``'noise'``: independent noise columns; ``'mixed'``: one clean copy and two very noisy copies."""
    rng = np.random.default_rng(seed)
    latent, other = rng.standard_normal(n), rng.standard_normal(n)
    if kind == "noise":
        X = pd.DataFrame({"strong": other, **{f"nz{j}": rng.standard_normal(n) for j in range(5)}})
    elif kind == "mixed":
        X = pd.DataFrame({"strong": other, "dup_a": latent + 0.05 * rng.standard_normal(n), "dup_b": latent + rng.standard_normal(n), "dup_c": latent + rng.standard_normal(n), "nz": rng.standard_normal(n)})
    else:
        X = pd.DataFrame({"strong": other, **{f"dup_{c}": latent + 0.15 * rng.standard_normal(n) for c in "abc"}, "noise_0": rng.standard_normal(n), "noise_1": rng.standard_normal(n)})
    y = pd.Series((2 * other + latent + 0.3 * rng.standard_normal(n) > 0).astype(int))
    return X, y


def _swaps(n: int, seed: int, kind: str) -> int:
    """Number of swaps of one fit."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _frame(n, seed, kind)
    m = MRMR(dcd_enable=True, fe_max_steps=0, dcd_tau_cluster="auto", dcd_cluster_size_threshold=2, dcd_swap_npermutations=199, dcd_swap_alpha=0.05, verbose=0, random_seed=0).fit(X, y)
    return int(m.dcd_["n_swaps"])


@pytest.mark.parametrize("n", [4000, 30000])
def test_swap_fires_on_a_noisy_cluster_at_every_size(n):
    """At least 7 of 8 frames fire a swap (the invariant was 'all six' at 4000 rows only by luck of the sign of a tiny gap)."""
    fired = sum(_swaps(n, seed, "dups") >= 1 for seed in range(8))
    assert fired >= 7, fired


@pytest.mark.parametrize("kind", ["noise", "mixed"])
def test_no_false_swaps_on_noise_or_a_mostly_noisy_cluster(kind):
    """At most one of 8 frames swaps (alpha 0.05, 199 permutations)."""
    assert sum(_swaps(8000, seed, kind) >= 1 for seed in range(8)) <= 1
