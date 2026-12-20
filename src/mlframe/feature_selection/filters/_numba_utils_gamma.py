"""The G-test tail of the MDLP analytic split test (``chi2.sf`` through the regularised upper incomplete gamma), a leaf of the ``_numba_utils`` family.

Hosted on its own so the modules that read it (``_numba_utils_cross_module``, ``_numba_utils_mdlp_weighted``, ``_numba_utils_root_decision``) import a module that imports none of them.
"""

from __future__ import annotations

import math

from numba import njit


@njit(cache=True, nogil=True)
def _gammaincc_nb(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x); the chi-square survival is Q(df/2, g/2). Matches scipy to ~3e-14."""
    if x <= 0.0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        s = 1.0 / a
        d = s
        for _ in range(10000):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-16:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - gln)
    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


@njit(cache=True, nogil=True)
def _analytic_p_value(mi: float, n: int, n_classes: int) -> float:
    """G-test tail of a 2 x n_classes table (df = n_classes - 1), as ``analytic_mi_null`` computes it."""
    df = n_classes - 1
    if df <= 0 or n <= 0 or mi <= 0.0:
        return 1.0
    p = _gammaincc_nb(0.5 * df, 0.5 * 2.0 * float(n) * mi)
    return min(1.0, max(0.0, float(p)))
