"""13-F6: the joint_hist sweep keeps the worse of a uniform and a Dirichlet-skewed class draw per cell."""

from __future__ import annotations

import numpy as np
import pytest


def test_each_large_cell_is_measured_on_both_distributions_and_keeps_the_worse_wall(monkeypatch):
    """A 200k-row cell is timed on two different sample sets and the larger wall is recorded."""
    pytest.importorskip("cupy")
    from mlframe.feature_selection._benchmarks.kernel_tuning_cache import _auto_tune_sweeps_a as sweeps, auto_tune

    monkeypatch.setattr(auto_tune, "_N_SAMPLES_AXIS", (200_000,))
    monkeypatch.setattr(auto_tune, "_NBINS_AXIS", ((5, 5),))
    monkeypatch.setattr(auto_tune, "_BLOCK_SIZE_AXIS", (256,))
    seen = []

    def fake_measure(kernel, grid_x, block_size, args, n_iters, shared_mem_bytes):
        """Record the x sample of every timed call; the second one (skewed) is slower."""
        seen.append(np.asarray(args[0].get()))
        return 1.0 if len(seen) % 2 else 5.0

    monkeypatch.setattr(auto_tune, "_measure_one", fake_measure)
    regions = sweeps._run_sweep_joint_hist(n_iters=1)
    # shared + global variants, two distributions each
    assert len(seen) == 4
    assert not np.array_equal(seen[0], seen[1])  # a uniform and a skewed draw, not the same data twice
    assert regions and all(r["wall_ms"] == 5.0 for r in regions if r["wall_ms"] is not None)
