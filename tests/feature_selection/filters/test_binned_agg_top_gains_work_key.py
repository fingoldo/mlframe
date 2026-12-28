"""The permutation loop of ``linear_usability_keeps`` asks the tuning cache with the draw count that carries its work (draws x candidates x cells), not the batch of draws alone."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _binned_agg_top_gains_ktc as tg
from tests.conftest import _need_cuda


def test_the_sweep_pair_keys_by_its_own_draws():
    """The sweep's own pair (6 candidates over 24 cells) keys by its draw count; more candidates or cells key by proportionally more draws."""
    assert tg.equivalent_sweep_draws(500, tg._SWEEP_CANDS, tg._SWEEP_CELLS) == 500
    assert tg.equivalent_sweep_draws(500, 10 * tg._SWEEP_CANDS, tg._SWEEP_CELLS) == 5000
    assert tg.equivalent_sweep_draws(500, tg._SWEEP_CANDS, 2 * tg._SWEEP_CELLS) == 1000
    assert tg.equivalent_sweep_draws(1, 1, 1) == 1


def test_a_batch_of_many_candidates_asks_with_its_work(monkeypatch):
    """A 500-draw batch of 300 candidates is keyed past the 500-draw host region: the cache sees 25000 draws and the device answers."""
    asked = []

    class _Spec:
        """A cache stand-in."""

        def choose(self, n_samples):
            """Device above the 500-draw host region, recording the key."""
            asked.append(n_samples)
            return "device" if n_samples > 500 else "host"

    monkeypatch.setattr(tg, "_SPEC", _Spec())
    monkeypatch.setattr(tg, "_dev", lambda u, prep, sums, m, **_kwargs: np.full(u.shape[0], 7.0))
    monkeypatch.setattr(tg, "_host", lambda *a, **_kwargs: pytest.fail("the host ran for a device-sized call"))
    out = tg.top_gains_auto(np.random.default_rng(0).random((500, tg._SWEEP_CELLS)), {}, {}, np.zeros((300, tg._SWEEP_CELLS)))
    assert asked == [25000] and out.tolist() == [7.0] * 500


def test_a_declining_device_leaves_the_answer_to_the_host(monkeypatch):
    """The device returns None (a shape past its bounds): the host answers."""

    class _Spec:
        """A cache stand-in."""

        def choose(self, n_samples):
            """Always the device."""
            return "device"

    monkeypatch.setattr(tg, "_SPEC", _Spec())
    monkeypatch.setattr(tg, "_dev", lambda *a, **_kwargs: None)
    monkeypatch.setattr(tg, "_host", lambda u, *a, **_kwargs: np.full(u.shape[0], 3.0))
    assert tg.top_gains_auto(np.zeros((4, 5)), {}, {}, np.zeros((2, 5))).tolist() == [3.0] * 4


@pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")
def test_device_and_host_agree_on_a_wide_candidate_pool():
    """The sweep's pair with 120 candidate cell-mean vectors: the device maxima equal the host ones (the twin contract the cache relies on)."""
    prep, sums, _means, n_cells = tg._sweep_state()
    means = np.random.default_rng(3).standard_normal((120, n_cells))
    u = np.random.default_rng(4).random((300, n_cells))
    dev = tg._dev(u, prep, sums, means)
    assert dev is not None, "the device twin declined on a usable device"
    host = tg._host(u, prep, sums, means)
    err = float(np.max(np.abs(np.asarray(dev) - host) / np.maximum(np.abs(host), 1.0)))
    assert np.asarray(dev).shape == host.shape and err <= 1e-9, err
