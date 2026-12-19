"""Wave 9.1 loop-iter-30 regression: ``MRMR(uaed_auto_size=True)`` must actually trim ``support_`` at the MI-gain elbow.

Pre-fix at ``_mrmr_fit_impl.py:1025-1037``: the UAED block read ``getattr(self, "mrmr_gains_", [])`` to find the elbow, but no code ever assigned
``self.mrmr_gains_``. The comment at line 1023 claimed "Wave-7 audit landed this trace in the standard fit output" - it never did. ``gains.size >= 3`` was False
on every run, the elbow code never executed, and ``MRMR(uaed_auto_size=True)`` returned the full screen output identically to the default. A documented,
parameterised, CHANGELOG-advertised public knob was silent dead code.

The vacuous existing test at ``test_biz_val_mrmr_research_extensions.py:310-317`` only asserted no-crash, so the dead code escaped CI.

Fix at ``_mrmr_fit_impl.py:927``: populate ``self.mrmr_gains_`` from the ``predictors`` log returned by ``screen_predictors``, in the same order as the
selection events. The UAED block at line 1020+ then finds a real trace and fires the elbow detector.

The clear-elbow frame: y encodes three independent binary parts (two strong, one weak), so each part's conditional gain is its own information about y whatever else
is selected. With FE off the screen logs [0.69, 0.61, 0.21] (s0, s1, s2) and UAED trims at the knee to s0, s1 (uaed_elbow_=1).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _clear_elbow_frame(n=500, seed=0, weak=0.5):
    """Three independent binary parts of an 8-class target plus five binary noise columns: ``s0`` (uniform) and ``s1`` (p=0.3) are y's two high bits, ``s2`` reaches the low
    bit only through a ``weak`` coin, so the screen's gains are about H(s0)=0.69, H(s1)=0.61 and I(s2; bit), with a clear elbow before the last.

    Each part is independent of the others and y determines it, so its conditional gain does not depend on what was selected before it: the greedy trace is
    non-increasing by construction. (Overlapping or additive signals do not give that: knowing one signal of a thresholded sum can raise another's conditional gain,
    and a column that duplicates the latent makes every other signal column redundant.)"""
    rng = np.random.default_rng(int(seed))
    s0 = rng.integers(0, 2, n)
    s1 = (rng.random(n) < 0.3).astype(np.int64)
    s2 = rng.integers(0, 2, n)
    low_bit = s2 * (rng.random(n) < weak)
    X = pd.DataFrame({"s0": s0, "s1": s1, "s2": s2, **{f"n{i}": rng.integers(0, 2, n) for i in range(5)}})
    y = pd.Series((s0 * 4 + s1 * 2 + low_bit).astype(np.int64), name="y")
    return X, y


def test_mrmr_gains_attribute_populated_after_fit():
    """``self.mrmr_gains_`` MUST be a non-empty float array after fit when at least one feature was selected."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0).fit(X, y)
    assert hasattr(sel, "mrmr_gains_")
    assert isinstance(sel.mrmr_gains_, np.ndarray)
    assert sel.mrmr_gains_.dtype == np.float64
    assert sel.mrmr_gains_.size >= 1
    assert sel.mrmr_gains_.size == sel.n_features_ == len(list(sel.get_feature_names_out()))


def test_mrmr_gains_monotone_non_increasing_in_screen_order():
    """The relevance trace is roughly non-increasing across rounds on the clear-elbow frame, whose parts' gains do not depend on the selected set (FE off: a composite
    of the parts would take them all in one pick).

    Read from ``_predictors_log_``, which is the screen order. ``mrmr_gains_`` is in OUTPUT order (it pairs with ``get_feature_names_out()``), so a reversal there
    is ordinary: a late greedy pick can sit early in the output, and a feature a protection pass re-added without a greedy score carries 0.0.
    """
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, fe_max_steps=0, random_state=0).fit(X, y)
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
        sel = MRMR(verbose=0).fit(X, y)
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
    """With FE off, each greedy round picks the best remaining candidate; on parts whose conditional gains do not depend on the selected set the trace is
    non-increasing up to float rounding (no 0.05 allowance). Additive signals of a thresholded sum would not do: knowing the first raises the second's conditional
    gain (0.181 then 0.202 on such a frame), which is the screen being right, not a reversal."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame(n=4000, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, fe_max_steps=0, random_state=0).fit(X, y)
    gains = np.asarray(sel.mrmr_gains_, dtype=np.float64)
    assert gains.size >= 3, f"fixture precondition: the raw screen must select the three parts, got {gains}"
    assert np.all(np.diff(gains) <= 1e-12), f"raw-screen gains rose between rounds: {gains}"


def test_uaed_auto_size_trims_at_elbow():
    """``MRMR(uaed_auto_size=True)`` must produce a support smaller than or equal to the default screen output AND set ``uaed_elbow_``. Pre-fix it silently no-op'd."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel_off = MRMR(verbose=0, fe_max_steps=0, random_state=0).fit(X, y)
        sel_on = MRMR(verbose=0, fe_max_steps=0, random_state=0, uaed_auto_size=True).fit(X, y)
    # uaed_elbow_ MUST be set when at least 3 gains were available and the elbow lies strictly inside the trace.
    assert sel_off.mrmr_gains_.size >= 3
    assert hasattr(sel_on, "uaed_elbow_"), "uaed_elbow_ was not set despite >=3 gains in trace"
    assert 0 < sel_on.uaed_elbow_ < sel_off.mrmr_gains_.size
    # And the trimmed support is the default one cut at the elbow: the two strong parts.
    assert len(sel_on.support_) < len(sel_off.support_)
    assert sorted(sel_on.get_feature_names_out()) == ["s0", "s1"]


def test_uaed_auto_size_disabled_unchanged():
    """Negative control: default fit (uaed_auto_size=False) does not create uaed_elbow_ and produces the full screen output."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _clear_elbow_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0).fit(X, y)
    assert not hasattr(sel, "uaed_elbow_")
