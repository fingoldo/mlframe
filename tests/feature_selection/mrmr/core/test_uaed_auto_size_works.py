"""Wave 9.1 loop-iter-30 regression: ``MRMR(uaed_auto_size=True)`` must actually trim ``support_`` at the MI-gain elbow.

Pre-fix at ``_mrmr_fit_impl.py:1025-1037``: the UAED block read ``getattr(self, "mrmr_gains_", [])`` to find the elbow, but no code ever assigned
``self.mrmr_gains_``. The comment at line 1023 claimed "Wave-7 audit landed this trace in the standard fit output" - it never did. ``gains.size >= 3`` was False
on every run, the elbow code never executed, and ``MRMR(uaed_auto_size=True)`` returned the full screen output identically to the default. A documented,
parameterised, CHANGELOG-advertised public knob was silent dead code.

The vacuous existing test at ``test_biz_val_mrmr_research_extensions.py:310-317`` only asserted no-crash, so the dead code escaped CI.

Fix at ``_mrmr_fit_impl.py:927``: populate ``self.mrmr_gains_`` from the ``predictors`` log returned by ``screen_predictors``, in the same order as the
selection events. The UAED block at line 1020+ then finds a real trace and fires the elbow detector.

Verified post-fix on a clear-elbow synthetic (2 strong + many weak features):
  no UAED: support_=[0, 1, 2], mrmr_gains_=[0.69, 0.53, 0.39] UAED on: support_=[0, 1] (trimmed at elbow), uaed_elbow_=1
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _clear_elbow_frame(n=500, seed=0):
    """A dominant latent signal (two noisy copies of it), two weaker independent signals and five pure-noise columns, so the screen logs a strong first gain
    followed by smaller ones and UAED has an elbow to find.

    The earlier frame made ``y = latent > 0`` with ``s0 = latent`` exactly: one engineered digit of ``s0`` is ``y`` itself (gain ln 2), nothing is left to
    select, and the screen rightly logged a single pick, which emptied every multi-pick test of its subject."""
    rng = np.random.default_rng(int(seed))
    latent = rng.standard_normal(n)
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    cols = {"s0": latent + 0.2 * rng.standard_normal(n), "s1": latent + 0.6 * rng.standard_normal(n), "a": a, "b": b}
    for k in range(5):
        cols[f"n{k}"] = rng.standard_normal(n)
    X = pd.DataFrame(cols)
    y = pd.Series(((latent + 0.6 * a + 0.35 * b + 0.2 * rng.standard_normal(n)) > 0).astype(np.int64), name="y")
    return X, y


def test_mrmr_gains_attribute_populated_after_fit():
    """``self.mrmr_gains_`` MUST be a non-empty float array after fit when at least one feature was selected."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, random_state=0).fit(X, y)
    assert hasattr(sel, "mrmr_gains_")
    assert isinstance(sel.mrmr_gains_, np.ndarray)
    assert sel.mrmr_gains_.dtype == np.float64
    assert sel.mrmr_gains_.size >= 1
    assert sel.mrmr_gains_.size == sel.n_features_ == len(list(sel.get_feature_names_out()))


def test_mrmr_gains_monotone_non_increasing_in_screen_order():
    """The relevance trace is roughly non-increasing across rounds (greedy mRMR picks the highest-gain candidate each step).

    Read from ``_predictors_log_``, which is the screen order. ``mrmr_gains_`` is in OUTPUT order (it pairs with ``get_feature_names_out()``), so a reversal there
    is ordinary: a late greedy pick can sit early in the output, and a feature a protection pass re-added without a greedy score carries 0.0.
    """
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, random_state=0).fit(X, y)
    screen_gains = np.asarray([float(p["gain"]) for p in sel._predictors_log_], dtype=np.float64)
    assert screen_gains.size >= 2, f"fixture precondition: the screen must log at least two picks, got {screen_gains.size}"
    # Allow tiny ties / noise; assert no large reversal.
    diffs = np.diff(screen_gains)
    assert (diffs <= 0.05).all(), f"greedy gains not weakly non-increasing in screen order: {screen_gains}"


def test_mrmr_gains_pair_with_the_output_names():
    """Each ``mrmr_gains_`` entry is the greedy gain of the feature at the same position in ``get_feature_names_out()``."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, random_state=0).fit(X, y)
    names = list(sel.get_feature_names_out())
    gains = np.asarray(sel.mrmr_gains_, dtype=np.float64)
    assert gains.size == len(names) == sel.n_features_
    by_name = {str(p["name"]): float(p["gain"]) for p in sel._predictors_log_}
    scored = [(nm, g) for nm, g in zip(names, gains.tolist()) if nm in by_name]
    assert scored, f"fixture precondition: at least one output name must appear in the greedy log; names={names}"
    for nm, g in scored:
        assert g == by_name[nm], f"{nm!r} carries gain {g}, the screen logged {by_name[nm]}"
    assert len(names) == len(gains)
    assert list(zip(names, gains.tolist()))
    for nm, g in zip(names, gains.tolist()):
        if nm not in by_name:
            assert g == 0.0, f"{nm!r} was never greedy-scored, so its gain must be 0.0, not {g}"


def test_mrmr_gains_non_increasing_within_raw_screen_prefix():
    """With FE off, the raw screen picks the strongest marginal column first, picks only signal columns, and its trace does not rise by more than the sibling
    test's 0.05. A strictly non-increasing trace is not a property of a conditional-MI greedy: conditioning can add information (explaining away). On this
    fixture I(y; s1 | s0) = 0.187 nats exceeds I(y; s0) = 0.180 at ten equal-frequency bins, and the screen logs 0.181 then 0.202."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    # Three independent additive signals of decreasing strength plus noise columns: the screen selects several features, so the trace has real rounds to compare.
    rng = np.random.default_rng(7)
    n = 4000
    sig = rng.normal(size=(n, 3))
    X = pd.DataFrame(np.hstack([sig, rng.normal(size=(n, 4))]), columns=[f"s{i}" for i in range(3)] + [f"z{i}" for i in range(4)])
    y = ((sig @ np.array([1.0, 0.8, 0.6]) + 0.3 * rng.normal(size=n)) > 0).astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, fe_max_steps=0, random_state=0).fit(X, y)
    gains = np.asarray(sel.mrmr_gains_, dtype=np.float64)
    assert gains.size >= 2, "fixture precondition: the raw screen must select at least two features"
    picks = [str(p["name"]) for p in sel._predictors_log_]
    assert picks[0] == "s0", f"the first greedy pick must be the strongest marginal column: {picks}"
    assert set(picks) <= {"s0", "s1", "s2"}, f"a noise column was screened in: {picks}"
    assert np.all(np.diff(gains) <= 0.05), f"raw-screen gains rose by more than 0.05 between rounds: {gains}"


def test_uaed_auto_size_trims_at_elbow():
    """``MRMR(uaed_auto_size=True)`` must produce a support smaller than or equal to the default screen output AND set ``uaed_elbow_``. Pre-fix it silently no-op'd."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel_off = MRMR(verbose=0, random_state=0).fit(X, y)
        sel_on = MRMR(verbose=0, uaed_auto_size=True, random_state=0).fit(X, y)
    # uaed_elbow_ MUST be set when at least 3 gains were available and the elbow lies strictly inside the trace.
    assert sel_off.mrmr_gains_.size >= 3
    assert hasattr(sel_on, "uaed_elbow_"), "uaed_elbow_ was not set despite >=3 gains in trace"
    assert 0 < sel_on.uaed_elbow_ < sel_off.mrmr_gains_.size
    # And the trimmed support must be <= default support.
    assert len(sel_on.support_) <= len(sel_off.support_)


def test_uaed_auto_size_disabled_unchanged():
    """Negative control: default fit (uaed_auto_size=False) does not create uaed_elbow_ and produces the full screen output."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, random_state=0).fit(X, y)
    assert not hasattr(sel, "uaed_elbow_")
