"""The measured host routes (``pyutilz`` ``host_route``) of the five njit-versus-BLAS sites: each route is registered as a ``host_route_*`` entry that starts no sweep at fit time; with nothing stored its
answer is the old constant rule on both sides of the cutoff (and follows a changed constant); a forced route runs the form it names with the dims the site passes, and every form returns the same result.
"""

import numba
import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_accuracy_gate_newton as N
from mlframe.feature_selection.filters import _fe_accuracy_gate_newton_route_ktc as NR
from mlframe.feature_selection.filters import _fe_credit_parsimony as CP
from mlframe.feature_selection.filters import _fe_credit_parsimony_route_ktc as CR
from mlframe.feature_selection.filters import _fe_probe_ridge as PR
from mlframe.feature_selection.filters import _fe_probe_ridge_route_ktc as PRR
from mlframe.feature_selection.filters import _residual_rescue_fe as RR
from mlframe.feature_selection.filters import _residual_rescue_gram_route_ktc as RRR
from mlframe.feature_selection.filters import _sliced_inverse_regression_fe as SI
from mlframe.feature_selection.filters import _sliced_inverse_regression_route_ktc as SIR

ROUTES = [CR.ROUTE, PRR.ROUTE, SIR.ROUTE, RRR.ROUTE, NR.ROUTE]


def _force(monkeypatch, route, name):
    """Make ``route`` answer ``name`` and return the list of the dims it was asked for."""
    asked: list = []

    def _answer(**dims):
        """Record the dims, answer the forced form."""
        asked.append(dims)
        return name

    monkeypatch.setattr(route.spec, "choose", _answer)
    return asked


@pytest.mark.parametrize("route", ROUTES, ids=lambda r: r.name)
def test_every_route_is_registered_and_never_sweeps_at_fit_time(route):
    """The entry is ``host_route_<name>``, host-only, and ``choose`` is a pure read."""
    assert route.spec.kernel_name == f"host_route_{route.name}" and route.spec.gpu_capable is False and route.spec.sweep_at_fit is False
    assert route.spec.salt > 0 and route.spec.axes


def test_credit_parsimony_fallback_is_the_column_constant(monkeypatch):
    """njit up to ``_NJIT_MAX_COLUMNS`` columns, BLAS beyond; a changed constant moves the answer."""
    assert CR._fallback(CP._NJIT_MAX_COLUMNS) == "njit" and CR._fallback(CP._NJIT_MAX_COLUMNS + 1) == "blas"
    monkeypatch.setattr(CP, "_NJIT_MAX_COLUMNS", 4)
    assert CR._fallback(5) == "blas" and CR._fallback(4) == "njit"


def test_probe_ridge_fallback_is_the_column_constant(monkeypatch):
    """njit up to ``NJIT_MAX_COLUMNS`` columns whatever the rows."""
    assert PRR._fallback(10**6, PR.NJIT_MAX_COLUMNS) == "njit" and PRR._fallback(20_000, PR.NJIT_MAX_COLUMNS + 1) == "blas"
    monkeypatch.setattr(PR, "NJIT_MAX_COLUMNS", 3)
    assert PRR._fallback(100, 4) == "blas"


def test_sir_fallback_is_the_column_constant(monkeypatch):
    """njit up to ``_NJIT_MAX_COLUMNS`` columns whatever the rows."""
    assert SIR._fallback(1000, SI._NJIT_MAX_COLUMNS) == "njit" and SIR._fallback(1000, SI._NJIT_MAX_COLUMNS + 1) == "blas"
    monkeypatch.setattr(SI, "_NJIT_MAX_COLUMNS", 0)
    assert SIR._fallback(1000, 1) == "blas"


def test_rescue_gram_fallback_needs_both_constants(monkeypatch):
    """njit only for at most ``_NJIT_GRAM_MAX_P`` columns on at most ``_NJIT_GRAM_MAX_ROWS`` rows."""
    p, n = RR._NJIT_GRAM_MAX_P, RR._NJIT_GRAM_MAX_ROWS
    assert RRR._fallback(n, p) == "njit" and RRR._fallback(n + 1, p) == "blas" and RRR._fallback(n, p + 1) == "blas"
    monkeypatch.setattr(RR, "_NJIT_GRAM_MAX_ROWS", 10)
    assert RRR._fallback(11, 2) == "blas"


def test_newton_fallback_has_three_regions(monkeypatch):
    """BLAS from ``_BLAS_MIN_COLUMNS`` columns, else parallel from ``_PARALLEL_MIN_WORK`` of ``n p^2``, else serial."""
    assert NR._fallback(10**6, N._BLAS_MIN_COLUMNS) == "blas" and NR._fallback(10**6, N._BLAS_MIN_COLUMNS - 1) == "parallel" and NR._fallback(10, 3) == "serial"
    monkeypatch.setattr(N, "_PARALLEL_MIN_WORK", 1.0)
    assert NR._fallback(10, 3) == "parallel"


def test_the_empty_cache_answers_with_the_fallback(monkeypatch, tmp_path):
    """With nothing stored the route answer equals the fallback's, and no sweep thread is started."""
    from pyutilz.performance.kernel_tuning.cache import KernelTuningCache

    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    spawned: list = []
    monkeypatch.setattr(KernelTuningCache, "_spawn_async_sweep", lambda self, *a, **k: spawned.append(1))
    assert CR.oof_route(6) == CR._fallback(6) and CR.oof_route(500) == CR._fallback(500)
    assert NR.newton_route(10_000, 20) == NR._fallback(10_000, 20)
    assert spawned == []


@pytest.mark.parametrize("form", ["njit", "blas"])
def test_credit_parsimony_forms_agree(monkeypatch, form):
    """Both forms give the same per-row out-of-fold errors, and the site asks the route with its column count."""
    rng = np.random.default_rng(0)
    design = rng.standard_normal((800, 6))
    y = design @ rng.standard_normal(6) + 0.5 * rng.standard_normal(800)
    folds = rng.permutation(800) % CP.FOLDS
    reference = CR.oof_blas_form(design, y, folds)
    asked = _force(monkeypatch, CR.ROUTE, form)
    np.testing.assert_allclose(CP.oof_squared_error(design, y, folds), reference, rtol=1e-8, atol=1e-10)
    assert asked == [{"k": 6}]


@pytest.mark.parametrize("form", ["njit", "blas"])
def test_probe_ridge_forms_agree(monkeypatch, form):
    """Both forms give the same ridge weights and intercept, and the site asks the route with rows and columns."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((900, 5))
    y = X @ rng.standard_normal(5) + 0.3 * rng.standard_normal(900)
    reference = PR.fit_ridge_closed_form(X, y, 1.0)
    asked = _force(monkeypatch, PRR.ROUTE, form)
    got = PR.fit_ridge_closed_form(X, y, 1.0)
    np.testing.assert_allclose(got[0], reference[0], rtol=1e-8)
    assert asked and asked[0] == {"n": 900, "p": 5}


@pytest.mark.parametrize("form", ["njit", "blas"])
def test_sir_forms_agree(monkeypatch, form):
    """Both forms give the same SIR mean and directions, and the site asks the route with rows and columns."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((2_000, 6))
    y = np.tanh(X[:, 0] + 0.5 * X[:, 1]) + 0.2 * rng.standard_normal(2_000)
    _force(monkeypatch, SIR.ROUTE, "blas")
    ref = SI._sir_fit(X, y, 10, 1, "t")
    asked = _force(monkeypatch, SIR.ROUTE, form)
    got = SI._sir_fit(X, y, 10, 1, "t")
    np.testing.assert_allclose(got[0], ref[0], atol=1e-9)
    # the directions are stored in the fit's float32; the cosine is taken in float64, or float32 norms against a float64 dot product miss 1 by ~1e-7 for two identical vectors
    g, r = np.asarray(got[1][:, 0], dtype=np.float64), np.asarray(ref[1][:, 0], dtype=np.float64)
    assert abs(float(g @ r)) / (np.linalg.norm(g) * np.linalg.norm(r)) > 1 - 1e-9
    assert asked == [{"n": 2_000, "p": 6}]


@pytest.mark.parametrize("form", ["njit", "blas"])
def test_rescue_ols_forms_agree(monkeypatch, form):
    """Both forms give the same least-squares coefficients, and the site asks the route with rows and columns."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((700, 4))
    b = A @ rng.standard_normal(4) + 0.1 * rng.standard_normal(700)
    _force(monkeypatch, RRR.ROUTE, "blas")
    ref = RR._ols_solve(A, b)
    asked = _force(monkeypatch, RRR.ROUTE, form)
    np.testing.assert_allclose(RR._ols_solve(A, b), ref, rtol=1e-8)
    assert asked == [{"n": 700, "p": 4}]


@pytest.mark.parametrize("form", ["serial", "parallel", "blas"])
def test_newton_forms_agree(monkeypatch, form):
    """All three forms reach the same optimum, and the site asks the route with the rows and the columns including the intercept."""
    rng = np.random.default_rng(4)
    X = rng.standard_normal((1_500, 5))
    y = (X @ rng.standard_normal(5) + rng.logistic(size=1_500) > 0).astype(np.float64)
    _force(monkeypatch, NR.ROUTE, "blas")
    ref = N.fit_logistic_ridge_newton(X, y, 1.0)
    asked = _force(monkeypatch, NR.ROUTE, form)
    got = N.fit_logistic_ridge_newton(X, y, 1.0)
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-6, atol=1e-8)
    assert abs(got[1] - ref[1]) < 1e-6
    # Under NUMBA_DISABLE_JIT fit_logistic_ridge_newton takes the BLAS form without consulting the route (_fe_accuracy_gate_newton.py, the
    # ``numba.config.DISABLE_JIT`` branch): the interpreted scalar kernel would loop over every row, so the route is not asked.
    assert asked == ([] if numba.config.DISABLE_JIT else [{"n": 1_500, "p": 6}])
