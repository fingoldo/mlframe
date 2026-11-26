"""AUD23-16: the maxT floor is the ``ceil((B + 1) * q)``-th smallest null maximum, the threshold of the add-one exact test ``(1 + R) / (B + 1) <= 1 - q`` the family gates apply; ``np.quantile`` interpolated below it."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._permutation_null import maxt_floor


def test_the_floor_is_an_order_statistic_of_the_nulls_not_an_interpolation():
    """B = 200, q = 0.95: the 191st smallest (index 190); linear interpolation sat at index 189.05, between the 190th and the 191st."""
    maxes = np.arange(200, dtype=np.float64)
    assert maxt_floor(maxes, 0.95) == 190.0
    assert float(np.quantile(maxes, 0.95)) == pytest.approx(189.05)


@pytest.mark.parametrize("B", [25, 49, 99, 100, 199, 200])
def test_a_statistic_above_the_floor_passes_the_exact_test_and_one_at_it_does_not(B):
    """With distinct maxima: a candidate just above the floor has (1 + R) / (B + 1) <= 0.05, a candidate equal to the floor does not."""
    rng = np.random.default_rng(B)
    maxes = np.sort(rng.random(B))
    floor = maxt_floor(maxes, 0.95)
    above, at = floor + 1e-12, floor
    r_above = int((maxes >= above).sum())
    r_at = int((maxes >= at).sum())
    assert (1 + r_above) / (B + 1) <= 0.05 + 1e-12
    assert (1 + r_at) / (B + 1) > 0.05 or B < 19  # fewer than 19 nulls cannot reach 0.05 at all


def test_edges_and_order_do_not_matter():
    """An unsorted input, one value, an empty input: the floor is defined and equals the order statistic."""
    assert maxt_floor(np.array([3.0, 1.0, 2.0]), 0.5) == 2.0
    assert maxt_floor(np.array([7.0]), 0.95) == 7.0
    assert maxt_floor(np.array([]), 0.95) == 0.0
