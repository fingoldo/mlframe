"""``ShapProxiedFS._to_pandas`` rejects non-2-D input with a clear ValueError."""

import numpy as np
import pytest

from mlframe.feature_selection.shap_proxied_fs import ShapProxiedFS


def test_one_dim_input_raises_value_error():
    """A 1-D array raises ValueError naming the expected shape, not a bare IndexError."""
    with pytest.raises(ValueError, match="2-D"):
        ShapProxiedFS._to_pandas(np.arange(10))


def test_two_dim_input_gets_synthetic_names():
    """2-D arrays still get f0..fN names."""
    df = ShapProxiedFS._to_pandas(np.zeros((4, 2)))
    assert list(df.columns) == ["f0", "f1"]
