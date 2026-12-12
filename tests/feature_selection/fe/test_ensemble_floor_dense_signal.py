"""The ensemble-of-scorers FE layer's absolute floor on frames where most raw sources carry signal.

Its noise floor used to include a median + 3.5 MAD band over the raw baselines. That band assumes noise is the majority of the raw
sources; on a frame with three signal sources and two noise sources the median raw is a signal, the band rose above every engineered
score (1.28 and 1.91 against a best of 1.05), and the layer emitted nothing on every seed. The floor is now estimated on the engineered
scores, where noise stays the majority.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._orthogonal_scorer_auto_fe import hybrid_orth_mi_ensemble_fe
from tests.feature_selection.mrmr.biz_val.test_biz_value_mrmr_scorers.test_ensemble_uplift import _build_heterogeneous_fixture

_GENUINE = {"s_smooth__He3", "s_nonmono__He2"}  # the two basis columns whose engineered score beats their source's raw score


def _added(X: pd.DataFrame, y: np.ndarray, seed: int) -> list:
    """The engineered columns the layer appends with its default gates."""
    X_aug, _ = hybrid_orth_mi_ensemble_fe(X, y, degrees=(2, 3), basis="hermite", random_state=seed)
    return [c for c in X_aug.columns if c not in X.columns]


@pytest.mark.parametrize("seed", [1, 7, 13])
def test_dense_signal_frame_admits_the_genuine_basis_columns(seed):
    """Three of five sources carry signal: the layer admits both basis columns that beat their raw source, and nothing else."""
    X, y = _build_heterogeneous_fixture(seed, n=1500)
    added = _added(X, y.to_numpy(), seed)
    assert set(added) == _GENUINE, added


def test_noise_frames_admit_fewer_columns_than_one_signal_frame():
    """On six all-noise frames the layer admits fewer columns in total than it does on a single dense-signal frame."""
    noise_total = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(1000, 6)), columns=[f"n{i}" for i in range(6)])
        y = (rng.random(1000) < 0.5).astype(int)
        noise_total += len(_added(X, y, seed))
    X, y = _build_heterogeneous_fixture(1, n=1500)
    signal_count = len(_added(X, y.to_numpy(), 1))
    assert noise_total < signal_count, (noise_total, signal_count)
