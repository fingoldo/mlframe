"""EXPERIMENTAL prototype: Bernstein/Bezier basis + Jacobi/Gegenbauer generalised orthogonal basis.

NOT wired into prod. Candidate universal-approximation families NOT already in ``bases.py`` (which has Fourier / RBF /
Sigmoid / Pade) or ``hermite_fe`` (Hermite / Legendre / Chebyshev / Laguerre) or the spline/wavelet extra-basis path.

* Bernstein - ``B_{k,d}(t) = C(d,k) t^k (1-t)^(d-k)`` on ``t = (x - lo) / span`` in [0, 1]. Partition of unity, all-positive,
  variation-diminishing: a least-squares Bernstein fit cannot overshoot a bounded monotone/sigmoidal shape the way a global
  Chebyshev fit rings at the endpoints. The natural win is a bounded-domain saturating shape (CDF-like, dose-response plateau).

* Jacobi/Gegenbauer - ``P_n^{(alpha,beta)}`` generalises Legendre (alpha=beta=0) and Chebyshev (alpha=beta=-1/2). The point of
  the prototype is the HONEST redundancy check: does a tuned alpha/beta recover anything Legendre/Chebyshev cannot? If not, it is
  REDUNDANT (the catalog already spans the same polynomial space - different weighting, same span).

Each family fits via least-squares to y on the rows it scores (in-sample: fit and MI share the same rows; the prototype scores the fitted column's MI vs y, mirroring how the
existing extra-basis families are evaluated).
"""
from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from mlframe.feature_selection.filters._safe_scale import unit_interval
from scipy.special import comb, eval_jacobi, gegenbauer

__all__ = [
    "bernstein_design",
    "jacobi_design",
    "gegenbauer_design",
    "fit_basis_mi",
]


def _to_unit(x: np.ndarray) -> np.ndarray:
    """Affinely map ``x`` to [0, 1] using its own min/range; +1e-12 guards against a zero-range (constant) column."""
    c = np.asarray(x, dtype=_crit_np_dtype())

    return np.asarray(unit_interval(c))


def _to_pm1(x: np.ndarray) -> np.ndarray:
    """Affinely map ``x`` to [-1, 1] (the domain Jacobi/Gegenbauer polynomials are defined on)."""
    return 2.0 * _to_unit(x) - 1.0


def bernstein_design(x: np.ndarray, degree: int) -> np.ndarray:
    """(n, degree+1) Bernstein basis on x mapped to [0, 1]."""
    t = _to_unit(x)
    cols = [comb(degree, k) * t**k * (1.0 - t) ** (degree - k) for k in range(degree + 1)]
    return stack_columns(cols)


def jacobi_design(x: np.ndarray, degree: int, alpha: float, beta: float) -> np.ndarray:
    """(n, degree+1) Jacobi basis P_n^{(alpha,beta)} on x mapped to [-1, 1]."""
    z = _to_pm1(x)
    return stack_columns([eval_jacobi(n, alpha, beta, z) for n in range(degree + 1)])


def gegenbauer_design(x: np.ndarray, degree: int, lam: float) -> np.ndarray:
    """(n, degree+1) Gegenbauer (ultraspherical) basis C_n^{(lam)} on x mapped to [-1, 1]."""
    z = _to_pm1(x)
    return stack_columns([gegenbauer(n, lam)(z) for n in range(degree + 1)])


def fit_basis_mi(design: np.ndarray, y: np.ndarray, nbins: int = 12) -> float:
    """Least-squares fit of the design matrix to y, return MI of the fitted column vs y (fit and score use the SAME rows, i.e. in-sample).

    ``y`` is encoded through ``encode_y_for_classif_mi`` so a continuous target is quantile-binned instead of int-truncated.
    """
    from ._pairwise_modular_fe import _mi
    from ._y_encoding import encode_y_for_classif_mi

    coef, *_ = np.linalg.lstsq(design, np.asarray(y, dtype=_crit_np_dtype()), rcond=None)
    return _mi(design @ coef, encode_y_for_classif_mi(np.asarray(y)), nbins=nbins)
