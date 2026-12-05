"""Triple interaction-information KTC entry: four placements, sweep runs in each, the call sites equal the host sum."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _cat_triple_fe_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._cat_triple_fe import _TripleIIScorer, triple_interaction_information


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_codes_dispatcher_equals_host_sum():
    """Check that codes dispatcher equals host sum."""
    ca, cb, cc, y, _n_y = K._sweep_inputs({"n_samples": 4_000})
    assert K.ii3_codes_auto(ca, cb, cc, y) == pytest.approx(K._host_value(ca, cb, cc, y), abs=1e-8)


def test_public_function_matches_host_sum_on_parity_target():
    """Check that public function matches host sum on parity target."""
    rng = np.random.default_rng(1)
    a, b, c = (rng.integers(0, 2, 3_000) for _ in range(3))
    y = (a ^ b ^ c).astype(np.int64)
    got = triple_interaction_information(a, b, c, y)
    ca, cb, cc = (np.unique(v, return_inverse=True)[1].astype(np.int64) for v in (a, b, c))
    assert got == pytest.approx(K._host_value(ca, cb, cc, y), abs=1e-8) and got > 0.5


def test_scorer_ii3_equals_memoised_host(monkeypatch):
    """Check that scorer ii3 equals memoised host."""
    rng = np.random.default_rng(2)
    X = pd.DataFrame({k: rng.choice(list("abcd"), 2_000) for k in "xyz"})
    y = rng.integers(0, 3, 2_000)
    dev = _TripleIIScorer(X, y, None).ii3("x", "y", "z")
    monkeypatch.setattr(K, "ii3_device_or_none", lambda *a: None)
    host = _TripleIIScorer(X, y, None).ii3("x", "y", "z")
    assert dev == pytest.approx(host, abs=1e-8)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-8, atol=1e-10, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
