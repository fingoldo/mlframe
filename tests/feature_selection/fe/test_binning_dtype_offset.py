"""The device-free offset-versus-spread check of ``_binning_dtype`` agrees with the float64 numpy definition."""
import numpy as np

from mlframe.feature_selection.filters._hermite_fe_mi import _binning_dtype


def _reference(x):
    """The numpy definition the njit pass replaces."""
    x = np.asarray(x, dtype=np.float64)
    return bool(np.any(np.abs(x.mean(0)) > 1000.0 * np.maximum(x.std(0), np.finfo(np.float64).tiny)))


def test_binning_dtype_matches_reference() -> None:
    """Ordinary columns keep the criterion dtype; a column with a huge offset flips to float64, for both input dtypes and layouts."""
    r = np.random.default_rng(1)
    for dt in (np.float32, np.float64):
        x = r.normal(size=(5000, 7)).astype(dt)
        assert (_binning_dtype(x) == np.float64) == _reference(x)
        y = x.copy()
        y[:, 3] += 1e8
        assert _binning_dtype(y) == np.float64 and _reference(y)
        assert _binning_dtype(np.asfortranarray(y)) == np.float64
    c = np.full((100, 2), 5.0, dtype=np.float32)
    assert (_binning_dtype(c) == np.float64) == _reference(c)
