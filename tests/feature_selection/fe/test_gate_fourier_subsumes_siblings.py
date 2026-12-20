"""Pass 2 of the accuracy gate keeps a Fourier column that subsumes the siblings jointly approximating it, and still drops one an exact sibling carries."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._engineered_gates import _gate_fourier_columns


def _legendre3(t):
    """Legendre polynomial of degree 3."""
    return 0.5 * (5.0 * t**3 - 3.0 * t)


def _sine_frame(n=3000, seed=0):
    """One full sine period over ``x`` ~ U(-1, 1) in the target, the exact sine as the Fourier column, and two odd cubics (a tanh-Legendre and a
    Hermite) that approximate it only together, as the surviving base siblings."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    logit = 2.5 * np.sin(2.0 * np.pi * x) + 1.5 * rng.normal(size=n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    xs = (x - x.mean()) / x.std()
    X = pd.DataFrame({"x": x, "x__sin2": np.sin(2.0 * np.pi * x), "x__tnh_L3": _legendre3(np.tanh(xs)), "x__He3": xs**3 - 3.0 * xs})
    return X, y


def _square_frame(n=3000, seed=0):
    """A quadratic target, its exact He2 as the surviving sibling, and a cosine of the same distance from the centre as the Fourier column (it ranks
    the rows as the He2 does, so the two tie on the held-out AUC)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = ((x**2 - 1.0) + 0.5 * rng.normal(size=n) > 0).astype(int)
    z = (x - x.min()) / (x.max() - x.min())
    X = pd.DataFrame({"x": x, "x__cos1": np.cos(2.0 * np.pi * z), "x__He2": x**2 - 1.0})
    return X, y


def test_fourier_that_subsumes_its_approximating_siblings_is_kept():
    """The sine adds nothing over the two cubics together, but each cubic alone is weaker and adds nothing over the sine: the sine stays."""
    X, y = _sine_frame()
    dropped = _gate_fourier_columns(X, [("x__sin2", "x", True)], {"x": ["x__tnh_L3", "x__He3"]}, y, 0, None, True)
    assert dropped == []


def test_fourier_an_exact_sibling_carries_is_dropped():
    """The exact He2 of a quadratic target carries what the cosine does: on the tie the sibling stays and the cosine is still dropped."""
    X, y = _square_frame()
    dropped = _gate_fourier_columns(X, [("x__cos1", "x", True)], {"x": ["x__He2"]}, y, 0, None, True)
    assert dropped == ["x__cos1"]
