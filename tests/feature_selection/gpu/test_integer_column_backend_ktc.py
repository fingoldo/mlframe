"""is_integer_col KTC entry: four placements, sweep runs in each, call site equals the host verdict."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _integer_columns as H
from mlframe.feature_selection.filters import _integer_columns_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host_on_cases():
    """Check that equals host on cases."""
    rng = np.random.default_rng(1)
    whole = rng.integers(0, 50, 5_000).astype(np.float64)
    late = whole.copy()
    late[4_000] += 0.5
    for a in (whole, late, whole + 0.25, whole.astype(np.int32), np.array([np.nan, np.inf]), whole.astype(np.float32)):
        assert K.is_integer_col_auto(a) == H.is_integer_col(a)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K._auto._owner, K._auto._sweep_host, K._auto._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_fused_host_equals_numpy_form_on_edge_columns():
    """Check that fused host equals numpy form on edge columns."""
    import numpy as np
    from mlframe.feature_selection.filters import _integer_columns_ktc as K
    from mlframe.feature_selection.filters._integer_columns import is_integer_col

    base = np.arange(5_000, dtype=np.float64)
    cases = [base, base + 0.5, np.full(10, np.nan), np.array([np.inf, 1.0, np.nan]), np.array([np.inf]), base.astype(np.float32), np.concatenate([base, [0.25]]), np.array([], dtype=np.float64), base.astype(np.int32)]
    for c in cases:
        assert K._host_fast(c) == is_integer_col(c), c[:3]
