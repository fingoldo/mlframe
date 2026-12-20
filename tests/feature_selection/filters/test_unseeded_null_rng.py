"""An unseeded permutation null draws the same shuffles in every process.

The device and numba shuffle paths mapped ``random_seed=None`` to a fixed base seed while the host numpy path used OS entropy, so the same unseeded MRMR fit got a
different order-2 maxT floor on each run (0.0203 / 0.0173 / 0.0219 on the integer-lattice fixture) and admitted different engineered features."""

import subprocess
import sys

import numpy as np

from mlframe.feature_selection.filters._numba_utils_shuffle import UNSEEDED_NULL_SEED, null_rng
from mlframe.feature_selection.filters._permutation_null import _sequential_label_shuffles


def test_none_seed_maps_to_the_fixed_base_seed():
    """``null_rng(None)`` is the generator of the constant the device paths use; an explicit seed is passed through unchanged."""
    assert np.array_equal(null_rng(None).integers(0, 1 << 30, 8), np.random.default_rng(UNSEEDED_NULL_SEED).integers(0, 1 << 30, 8))
    assert np.array_equal(null_rng(7).integers(0, 1 << 30, 8), np.random.default_rng(7).integers(0, 1 << 30, 8))


def test_unseeded_label_shuffles_match_across_processes():
    """Two fresh interpreters draw the same unseeded shuffles (entropy seeding would differ with probability ~1)."""
    code = (
        "import numpy as np;"
        "from mlframe.feature_selection.filters._permutation_null import _sequential_label_shuffles as f;"
        "print(f(np.arange(50) % 3, 4, None).sum(axis=0).tolist())"
    )
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout for _ in range(2)]
    assert outs[0] == outs[1]
    assert np.array_equal(_sequential_label_shuffles(np.arange(50) % 3, 4, None), _sequential_label_shuffles(np.arange(50) % 3, 4, None))
