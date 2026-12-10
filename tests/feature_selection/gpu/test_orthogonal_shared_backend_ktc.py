"""Mean-fill KTC entry: four placements, sweep runs in each, the call site equals the numpy reference and fills in place."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _orthogonal_shared_ktc as K
from mlframe.feature_selection.filters._orthogonal_shared import mean_fill_nonfinite


def _numpy_reference(x: np.ndarray) -> None:
    """The numpy form of the fill (mask, nanmean, where): the oracle of the tests."""
    finite_mask = np.isfinite(x)
    if not finite_mask.all():
        fill = float(np.nanmean(x[finite_mask])) if finite_mask.any() else 0.0
        np.copyto(x, np.where(finite_mask, x, fill))


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_call_site_fills_in_place_like_numpy(dtype):
    """Check that call site fills in place like numpy."""
    (x,) = K._sweep_inputs({"n_samples": 5_000})
    x = x.astype(dtype)
    want = x.copy()
    _numpy_reference(want)
    got = x.copy()
    mean_fill_nonfinite(got)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    assert np.isfinite(got).all()


def test_no_finite_value_fills_zero_and_all_finite_is_untouched():
    """Check that no finite value fills zero and all finite is untouched."""
    allbad = np.asarray([np.nan, np.inf, -np.inf])
    mean_fill_nonfinite(allbad)
    assert not allbad.any()
    ok = np.arange(6.0)
    mean_fill_nonfinite(ok)
    np.testing.assert_array_equal(ok, np.arange(6.0))


def test_non_contiguous_and_two_dimensional_arrays_keep_their_layout():
    """Check that non contiguous and two dimensional arrays keep their layout."""
    base = np.arange(24.0).reshape(6, 4)
    base[1, 2] = np.nan
    view = base[:, ::2]
    want = view.copy()
    _numpy_reference(want)
    mean_fill_nonfinite(view)
    np.testing.assert_allclose(view, want)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-7, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_mean_fill_of_a_finite_column_skips_the_dispatch(monkeypatch):
    """A column with nothing to fill returns unchanged without the dispatched kernel; a column with a non-finite entry is still filled through it."""
    import numpy as np
    import pytest

    from mlframe.feature_selection.filters import _orthogonal_shared_ktc as S

    real = S._auto
    calls = []
    monkeypatch.setattr(S, "_auto", lambda *a, **k: calls.append(1) or real(*a, **k))
    for x in (np.arange(1000, dtype=np.float64), np.asfortranarray(np.ones((50, 4), dtype=np.float32))):
        before = x.copy()
        S.mean_fill_nonfinite_auto(x)
        np.testing.assert_array_equal(x, before)
    assert calls == []
    y = np.array([1.0, np.nan, 3.0, np.inf])
    S.mean_fill_nonfinite_auto(y)
    assert calls == [1]
    np.testing.assert_allclose(y, [1.0, 2.0, 3.0, 2.0])
    z = np.arange(12, dtype=np.float64).reshape(3, 4)[:, ::2].copy()
    z[0, 0] = np.nan
    S.mean_fill_nonfinite_auto(z)
    assert np.isfinite(z).all() and z[0, 0] == pytest.approx(np.mean(z.ravel()[1:]))
