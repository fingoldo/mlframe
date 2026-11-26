"""AUD23-25: ``entropy`` / ``entropy_miller_madow`` with ``min_occupancy`` drop the thin bins; the bins that stay must still be a distribution (sum 1), otherwise the result is not an entropy of anything."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.info_theory._entropy_kernels import entropy, entropy_miller_madow


def test_the_kept_bins_are_renormalised_after_the_thin_ones_are_dropped():
    """[0.5, 0.3, 0.2] with the 0.2 bin dropped is the distribution [0.625, 0.375]; its entropy is -sum p ln p of those, not of the unnormalised 0.5 and 0.3."""
    freqs = np.array([0.5, 0.3, 0.2])
    kept = np.array([0.5, 0.3]) / 0.8
    assert entropy(freqs, 0.25) == pytest.approx(float(-(kept * np.log(kept)).sum()), abs=1e-12)


def test_a_single_surviving_bin_is_a_deterministic_distribution():
    """Dropping the 0.4 bin of [0.6, 0.4] leaves one bin of mass 1: entropy 0 (the unnormalised kernel returned 0.3065 nats)."""
    assert entropy(np.array([0.6, 0.4]), 0.5) == pytest.approx(0.0, abs=1e-12)


def test_the_default_path_is_unchanged():
    """No ``min_occupancy``: zero bins are dropped and nothing is rescaled (bit-exact legacy values)."""
    freqs = np.array([0.5, 0.0, 0.25, 0.25])
    assert entropy(freqs) == float(-(np.array([0.5, 0.25, 0.25]) * np.log(np.array([0.5, 0.25, 0.25]))).sum())


def test_miller_madow_renormalises_too_and_keeps_its_correction_on_the_kept_bins():
    """Miller-Madow with the thin bin dropped equals the plug-in entropy of the renormalised bins plus (k - 1) / (2 n) of the kept bins."""
    freqs = np.array([0.5, 0.3, 0.2])
    kept = np.array([0.5, 0.3]) / 0.8
    plug = float(-(kept * np.log(kept)).sum())
    assert entropy_miller_madow(freqs, 100, 0.25) == pytest.approx(plug + (2 - 1) / (2 * 100), abs=1e-12)
