"""use_floor must keep values that are already on the decimal grid."""

import numpy as np

from mlframe.competition.float_precision_denoise import FloatPrecisionDenoiser


def test_floor_keeps_exact_grid_values() -> None:
    """0.29 * 100 is 28.999999999999996 in float64; flooring must not shift it to 0.28."""
    den = FloatPrecisionDenoiser(use_floor=True)
    den.denominator_ = 100.0
    out = den.transform([0.29, 0.5, 0.57])
    np.testing.assert_allclose(out, [0.29, 0.5, 0.57])
