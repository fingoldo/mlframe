"""The post-retention support pass bins a replayed engineered column on the host: its codes go into the host data matrix, so a device bin would upload the column and copy the codes back."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._mrmr_fit_impl._assign_support_tail import _replay_engineered_continuous


def test_replayed_survivor_is_binned_with_host_only():
    """A survivor missing from the code matrix gets its column replayed and binned with ``host_only=True``."""
    seen: list = []

    def qbin(values, nbins, host_only=False):
        """Records the bin count, the host_only flag and the shape of the call."""
        seen.append((nbins, host_only, values.shape))
        return np.zeros(values.shape[0], dtype=np.int64)

    cont: dict = {}
    cols: list = ["a"]
    extra: list = []
    _replay_engineered_continuous({"eng": object()}, cont, cols, extra, None, lambda recipe, X: np.arange(50, dtype=np.float64), qbin, 50)
    assert seen == [(10, True, (50,))]
    assert cols == ["a", "eng"] and len(extra) == 1 and cont["eng"].shape == (50,)
