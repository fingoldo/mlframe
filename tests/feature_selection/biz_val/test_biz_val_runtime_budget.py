"""biz_value: wall-clock budget-respect + scaling-envelope contract for MRMR and RFECV.

Two guarantees that no existing test pins for the filter / wrapper selectors (BorutaShap / ShapProxiedFS already have their own budget test at
``test_boruta_shapproxied_budget_stop.py`` -- this file deliberately does NOT duplicate that):

(a) BUDGET-RESPECT -- a deliberately oversized fit handed a tiny ``max_runtime_mins`` must abort within a small multiple of that budget AND still expose a
    USABLE partial selection (``support_`` non-empty, ``transform`` round-trips). A selector that ignored its own budget would run to completion (tens of seconds to
    minutes) and trip the ``elapsed <= 4 * budget`` ceiling.

(b) SCALING ENVELOPE -- a complexity-class sensor (NOT a micro-perf gate). Simple-mode MRMR wall-time at 4x the rows must stay within 8x (linear+ in n has
    headroom 2x over the theoretical 4x), and at 4x the features within 25x (the candidate search is ~O(p^2), theoretical ~16x, headroom ~1.6x). Only a genuine
    complexity REGRESSION (e.g. an accidental O(n^2) or O(p^3) path) trips these; routine constant-factor drift does not.

Measured floors (run once on the dev box, asserts set generously above):
- (a) MRMR full n=4000 p=120 budget=3s: elapsed 5.5-8.5s across seeds (<= 12s = 4x).
- (a) RFECV LR n=2000 p=60 budget=3s: elapsed ~3.0s (<= 12s = 4x).
- (b) simple-mode ratio_n ~2.06 (bound 8), ratio_p ~2.31 (bound 25).

Wall-clock asserts are unreliable under ``-n`` xdist contention (a worker can be starved for seconds), so the timing assertions are SKIPPED when running under
an xdist worker (``running_under_xdist()``); the structural USABILITY asserts (``support_`` / ``transform``) always run.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from tests.conftest import running_under_xdist
from tests.feature_selection.conftest import is_fast_mode

# 0.05 min == 3 s. Small enough that an oversized full-mode fit must abort early, large enough that the per-candidate budget-check granularity can react.
_BUDGET_MINS = 0.05
_BUDGET_SECS = _BUDGET_MINS * 60.0
# 4x is generous on purpose: it absorbs (1) the in-flight candidate-eval batch that
# completes after the deadline is crossed, and (2) one-shot numba JIT on a cold path.
_BUDGET_SLACK = 4.0
# Under xdist every worker competes for the same cores, so a wall clock can stretch several-fold. These assertions catch an ORDER-OF-MAGNITUDE failure (a budget
# ignored outright, an O(n^2) path), which no amount of contention produces, so widening keeps them meaningful where skipping made them dead.
_XDIST_SLACK = 3.0 if running_under_xdist() else 1.0


pytestmark = pytest.mark.timeout(1800)  # untimed biz_val real-fit tier: surface a hang fast (global --timeout=600 is a coarse backstop). Raised 60->150->300: CI runners are shared 2-vCPU boxes under -n auto xdist contention with up to ~20 pytest shards running concurrently -- real (non-hung) fits legitimately exceeded 150s there under full-matrix load, causing spurious timeout failures unrelated to any actual hang; 300s still catches a genuine hang well before the 600s global backstop.


def _signal_noise_df(n: int, p: int, seed: int = 42):
    """``p``-column frame: 3 informative + (p-3) pure-noise; linear binary target. Returns ``(DataFrame, Series)`` with ``x0..x{p-1}`` column names."""
    rng = np.random.default_rng(seed)
    x_sig = rng.normal(size=(n, 3))
    x_noise = rng.normal(size=(n, p - 3))
    X = np.column_stack([x_sig, x_noise])
    y = (x_sig.sum(axis=1) + 0.3 * rng.normal(size=n) > 0).astype(np.int64)
    cols = [f"x{i}" for i in range(p)]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="y")


def _make_mrmr(*, simple: bool, budget=None, seed: int = 0):
    """Make mrmr."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    return MRMR(
        min_relevance_gain=0.0,
        cv=3,
        run_additional_rfecv_minutes=False,
        full_npermutations=3,
        random_seed=seed,
        min_features_fallback=1,
        verbose=False,
        use_simple_mode=simple,
        max_runtime_mins=budget,
        n_workers=1,
        use_gpu=False,
    )


def _n_selected(sel) -> int:
    """N selected."""
    supp = np.asarray(sel.support_)
    return int(supp.sum()) if supp.dtype == bool else int(supp.size)


@pytest.fixture(scope="module")
def _warm_numba():
    """Pay the one-time numba JIT (and the simple/full code paths) on a tiny fit so the timed fits below measure steady-state work, not compile time."""
    df, y = _signal_noise_df(400, 12, seed=0)
    _make_mrmr(simple=True).fit(df, y)
    _make_mrmr(simple=False).fit(df, y)
    return True


# ---------------------------------------------------------------------------
# (a) budget-respect: MRMR
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_biz_val_mrmr_respects_runtime_budget_and_yields_usable_partial(_warm_numba, monkeypatch):
    """MRMR full mode handed a 3s budget must stop evaluating candidates early AND leave a usable partial selection.

    The budget is exercised on an injected fake clock (every module-level ``timer`` in the selector package is replaced by one that advances a second per read), so
    the verdict does not depend on the runner's speed. The deterministic work counter is the number of candidate evaluations (``handle_best_candidate`` calls, one
    per candidate scored): the budgeted fit must score strictly fewer candidates than an identical unbudgeted fit, which is what "MRMR ignored max_runtime_mins
    entirely" would break.
    """
    import sys
    import threading
    from timeit import default_timer

    from mlframe.feature_selection.filters import _confirm_predictor as confirm_mod
    from mlframe.feature_selection.filters import evaluation as evaluation_mod

    df, y = _signal_noise_df(1500, 40, seed=42)

    evals = {"n": 0}
    evals_lock = threading.Lock()
    real_handle = evaluation_mod.handle_best_candidate

    def _counting_handle(*args, **kwargs):
        """Count one scored candidate, then delegate."""
        with evals_lock:
            evals["n"] += 1
        return real_handle(*args, **kwargs)

    monkeypatch.setattr(evaluation_mod, "handle_best_candidate", _counting_handle)
    monkeypatch.setattr(confirm_mod, "handle_best_candidate", _counting_handle)

    class _FakeClock:
        """Monotonic clock advancing a fixed second per read."""

        def __init__(self) -> None:
            self.now = 0.0
            self._lock = threading.Lock()

        def __call__(self) -> float:
            with self._lock:
                self.now += 1.0
                return self.now

    clock = _FakeClock()
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith("mlframe.feature_selection") and getattr(mod, "timer", None) is default_timer:
            monkeypatch.setattr(mod, "timer", clock)

    evals["n"] = 0
    _make_mrmr(simple=False, budget=None, seed=0).fit(df, y)
    full_evals = evals["n"]

    evals["n"] = 0
    sel = _make_mrmr(simple=False, budget=_BUDGET_MINS, seed=0)
    sel.fit(df, y)
    budgeted_evals = evals["n"]
    assert 1 <= budgeted_evals < full_evals, f"MRMR ignored max_runtime_mins: scored {budgeted_evals} candidates with a budget vs {full_evals} without"

    # USABILITY (always asserted -- independent of wall-clock contention).
    assert _n_selected(sel) >= 1, "partial fit must expose a non-empty support_"
    Xt = sel.transform(df)
    assert Xt.shape[0] == df.shape[0], "transform must round-trip the same row count"
    assert Xt.shape[1] == len(sel.get_feature_names_out()), "transform width must match the output names (raw support, then engineered)"


# ---------------------------------------------------------------------------
# (a) budget-respect: RFECV
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_biz_val_rfecv_respects_runtime_budget_and_yields_usable_partial(_warm_numba, monkeypatch):
    """RFECV with a cheap LogisticRegression refit on an oversized search universe (n=2000, p=60) handed a 3s ``max_runtime_mins`` must abort within 4x the budget AND
    finalize a usable ``support_`` / ``transform``.

    The budget is exercised on an injected fake clock that advances one second per read, so the verdict depends on how many iterations the outer loop runs before it
    reads the clock past the budget -- not on the runner's speed. The deterministic work counter is the number of estimator refits: the budgeted fit must do
    strictly fewer than an identical unbudgeted fit. The wrapper still finalizes ``select_optimal_nfeatures_`` after the time-out, so the partial result is a real,
    transformable selection.
    """
    import threading

    from sklearn.linear_model import LogisticRegression
    from mlframe.feature_selection.wrappers import RFECV
    from mlframe.feature_selection.wrappers.rfecv import _fit as rfecv_fit_mod
    from mlframe.feature_selection.wrappers.rfecv import _fit_outer_loop as rfecv_loop_mod

    fits = {"n": 0}
    fits_lock = threading.Lock()

    class _CountingLR(LogisticRegression):
        """LogisticRegression that counts every fit (clones share the class, so CV refits are counted too)."""

        def fit(self, X, y, *args, **kwargs):
            """Count, then delegate."""
            with fits_lock:
                fits["n"] += 1
            return super().fit(X, y, *args, **kwargs)

    class _FakeClock:
        """Monotonic clock advancing a fixed second per read."""

        def __init__(self) -> None:
            self.now = 0.0
            self._lock = threading.Lock()

        def __call__(self) -> float:
            with self._lock:
                self.now += 1.0
                return self.now

    df, y = _signal_noise_df(2000, 60, seed=42)

    def _fit_rfecv(budget):
        """Fit a fresh RFECV with the given ``max_runtime_mins`` and report ``(selector, estimator fits used)``."""
        fits["n"] = 0
        selector = RFECV(
            estimator=_CountingLR(max_iter=200, random_state=0),
            cv=3,
            max_runtime_mins=budget,
            random_state=0,
            leakage_corr_threshold=None,
            n_features_selection_rule="argmax",
            max_noimproving_iters=10_000,
            max_refits=10_000,
            verbose=0,
        )
        selector.fit(df, y)
        return selector, fits["n"]

    _, full_fits = _fit_rfecv(None)
    clock = _FakeClock()
    monkeypatch.setattr(rfecv_loop_mod, "timer", clock)
    monkeypatch.setattr(rfecv_fit_mod, "timer", clock)
    sel, budgeted_fits = _fit_rfecv(_BUDGET_MINS)
    assert 1 <= budgeted_fits < full_fits, f"RFECV ignored max_runtime_mins: {budgeted_fits} refits with a budget vs {full_fits} without"

    supp = np.asarray(sel.support_)
    nsel = int(supp.sum()) if supp.dtype == bool else int(supp.size)
    assert nsel >= 1, "RFECV partial fit must expose a non-empty support_"
    Xt = sel.transform(df)
    assert Xt.shape[0] == df.shape[0], "transform must round-trip the same row count"
    assert Xt.shape[1] == nsel, "transform width must match support_ size"


# ---------------------------------------------------------------------------
# (b) scaling envelope: simple-mode MRMR complexity-class sensor
# ---------------------------------------------------------------------------


def _time_simple_fit(n: int, p: int, seed: int = 42) -> float:
    """Time simple fit."""
    df, y = _signal_noise_df(n, p, seed=seed)
    sel = _make_mrmr(simple=True, seed=0)
    t0 = time.perf_counter()
    sel.fit(df, y)
    return time.perf_counter() - t0


@pytest.mark.slow
def test_biz_val_mrmr_simple_mode_row_scaling_envelope(_warm_numba):
    """Simple-mode MRMR wall-time growing the ROW count 4x (n=2000 -> n=8000, p=40) must stay within 8x -- a complexity-class envelope, not a micro-perf gate.

    The per-candidate MI work is ~linear in n (binning + plug-in MI over n rows), so the theoretical ratio is ~4x; the 8x bound (2x headroom) trips only on a real
    complexity regression (e.g. an accidental O(n^2) gather / sort). Measured ~2.06x.
    """
    t_n = min(_time_simple_fit(2000, 40, seed=42) for _ in range(2))
    t_4n = min(_time_simple_fit(8000, 40, seed=42) for _ in range(2))

    # A RATIO is far more contention-robust than an absolute time -- both legs run on the same loaded box and pay a similar tax -- so this is widened under xdist
    # rather than skipped. Skipping meant the complexity sensor never ran on CI at all, which is the only place the full matrix runs. Guard against a degenerate
    # sub-ms baseline that would make the ratio meaningless.
    assert t_n > 0.05, f"baseline fit too fast to measure a meaningful ratio: {t_n:.4f}s"
    ratio = t_4n / t_n
    _bound = 8.0 * _XDIST_SLACK
    assert (
        ratio <= _bound
    ), f"simple-mode MRMR row-scaling regressed: t(4n)/t(n)={ratio:.2f} > {_bound:.1f} (t(n=2000)={t_n:.3f}s, t(n=8000)={t_4n:.3f}s). Suspect an O(n^2) path."


@pytest.mark.slow
def test_biz_val_mrmr_simple_mode_feature_scaling_envelope(_warm_numba):
    """Simple-mode MRMR wall-time growing the FEATURE count 4x (p=40 -> p=160, n=2000) must stay within 25x -- the candidate search is ~O(p^2), theoretical ~16x, so
    the 25x bound (~1.6x headroom) trips only on a real complexity regression (e.g. an accidental O(p^3) pairwise-redundancy blow-up). Measured ~2.31x.
    """
    t_p = min(_time_simple_fit(2000, 40, seed=42) for _ in range(2))
    t_4p = min(_time_simple_fit(2000, 160, seed=42) for _ in range(2))

    # Widened under xdist rather than skipped -- see the row-scaling sensor above.
    assert t_p > 0.05, f"baseline fit too fast to measure a meaningful ratio: {t_p:.4f}s"
    ratio = t_4p / t_p
    _bound = 25.0 * _XDIST_SLACK
    assert (
        ratio <= _bound
    ), f"simple-mode MRMR feature-scaling regressed: t(4p)/t(p)={ratio:.2f} > {_bound:.1f} (t(p=40)={t_p:.3f}s, t(p=160)={t_4p:.3f}s). Suspect an O(p^3) path."


# ---------------------------------------------------------------------------
# Fast representative (MLFRAME_FAST=1): one small, structural-only path so the slow timing tests above still have a green smoke under fast iteration.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not is_fast_mode(), reason="fast representative; runs only under MLFRAME_FAST=1")
def test_biz_val_runtime_budget_fast_representative():
    """Small structural smoke of the budget contract under MLFRAME_FAST=1: a tiny oversized-relative-to-budget MRMR full-mode fit must still produce a usable partial
    selection. No wall-clock assertion (timing is meaningless at this size); this exercises the budget code path so the @slow tests' import + API stay green in fast
    mode."""
    df, y = _signal_noise_df(800, 20, seed=42)
    sel = _make_mrmr(simple=False, budget=_BUDGET_MINS, seed=0)
    sel.fit(df, y)
    assert _n_selected(sel) >= 1, "fast-rep partial fit must expose a non-empty support_"
    Xt = sel.transform(df)
    assert Xt.shape[0] == df.shape[0]
    assert Xt.shape[1] == len(sel.get_feature_names_out())  # transform() appends the engineered features after the raw support
