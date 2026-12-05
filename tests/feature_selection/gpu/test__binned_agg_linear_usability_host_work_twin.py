"""Device per-draw candidate maxima (argsort, permuted gains) equal the host permutation loop of `_binned_agg_linear_usability`, for two seeds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.feature_selection.gpu._gpu_support import has_device


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


from mlframe.feature_selection.filters._binned_agg_linear_usability import _mean_gains_by_cell, _pair_state
from mlframe.feature_selection.filters._binned_agg_linear_usability_host_work_twin_gpu import top_gains_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_top_gains_device_matches_host(seed):
    """Device top-gain values from a pair state match the host computation on seeded data."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n = 3000
    X = pd.DataFrame({"g": rng.standard_normal(n), "a": rng.standard_normal(n)})
    y = rng.integers(0, 3, n)
    cell_ids = rng.integers(0, 8, n)
    state = _pair_state(X, ["g", "a"], y, cell_ids, f"twin_seed_{seed}")
    assert state is not None
    prep, sums, n_cells = state["prep"], state["sums"], state["n_cells"]
    means = [rng.standard_normal(n_cells) for _ in range(3)]
    uniforms = rng.random((500, n_cells))
    order = np.argsort(uniforms, axis=1)
    host = np.max([_mean_gains_by_cell(prep, sums, m[order]) for m in means], axis=0)
    dev = top_gains_dev(prep, sums, np.asarray(means), uniforms)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-9
