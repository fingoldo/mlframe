"""The honest spec of a supervised MDLP fit is built on a side thread beside the categorisation, for the column order predicted from the frame; the fit takes it when the categorisation
returns that order, and selects what it selected with the spec built afterwards."""

import threading

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages import _honest_spec_early as E
from tests.feature_selection.binning_cases import binning_spec


def _mixed(n: int = 1500, seed: int = 0) -> "tuple[pd.DataFrame, np.ndarray]":
    """Float32, int8, categorical, bool, string and NaN-holding columns interleaved, with the integer target as a column, and the target."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"a": rng.standard_normal(n).astype(np.float32), "cat": pd.Categorical(rng.integers(0, 4, n).astype(str))})
    df["i"] = rng.integers(0, 9, n).astype(np.int8)
    df["flag"] = rng.random(n) < 0.3
    df["b"] = rng.standard_normal(n)
    df["s"] = pd.Series(rng.choice(["u", "v", "w"], n), dtype="string")
    m = rng.standard_normal(n).astype(np.float32)
    m[rng.random(n) < 0.1] = np.nan
    df["m"] = m
    df["y"] = y
    return df, y


def test_the_predicted_columns_are_the_categorisations():
    """The prediction equals the column list ``categorize_dataset`` returns for a supervised MDLP binning of a mixed frame."""
    from mlframe.feature_selection.filters.discretization import categorize_dataset

    df, y = _mixed()
    _data, cols, _nb = categorize_dataset(
        df=df, method="quantile", n_bins=10, dtype=np.int16, missing_strategy="separate_bin", binning=binning_spec("mdlp"), binning_kwargs={}, y_for_strategy=y, cache_dir=None
    )
    assert E.predicted_categorized_columns(df) == list(cols)


def test_a_different_column_list_is_not_taken():
    """``take`` refuses a spec built for another order or another target, so the hook builds it afresh."""
    df, y = _mixed()
    cols = E.predicted_categorized_columns(df)
    args = (y, 8, "mdlp")
    early = E.EarlyHonestSpec(df, cols, args)
    assert early.take(cols, args)[0]
    assert not early.take(list(reversed(cols)), args)[0]
    assert not early.take(cols, (1 - y, 8, "mdlp"))[0]
    assert not early.take(cols, (y, 6, "mdlp"))[0]


@pytest.mark.slow
def test_the_fit_takes_the_early_spec_and_selects_the_same(monkeypatch):
    """A fit with MDLP binning takes the spec built on the side thread; with the early start switched off it builds the spec after the categorisation and selects the same columns."""
    from mlframe.feature_selection._benchmarks.binning_label import binning_params
    from mlframe.feature_selection._benchmarks.profiling import family_scale as F
    from mlframe.feature_selection.filters import _honest_spec
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = F._make(3000, 24, 0)
    kw = dict(verbose=0, random_seed=0, n_jobs=1, **binning_params("mdlp"))
    taken, threads = [], []
    orig_take, orig_build = E.EarlyHonestSpec.take, _honest_spec.build_honest_spec

    def _take(self, cols, args):
        """Record whether the early spec was taken."""
        got = orig_take(self, cols, args)
        taken.append(got[0])
        return got

    def _build(*a, **k):
        """Record the thread of each spec build."""
        threads.append(threading.current_thread().name)
        return orig_build(*a, **k)

    monkeypatch.setattr(E.EarlyHonestSpec, "take", _take)
    monkeypatch.setattr(_honest_spec, "build_honest_spec", _build)
    early_fit = MRMR(**kw).fit(X, y)
    assert taken == [True] and threads == ["mlframe-honest-spec-early"], (taken, threads)
    monkeypatch.setattr(E, "start_early_honest_spec", lambda *a, **k: None)
    MRMR._FIT_CACHE.clear()  # the same inputs and params would replay the first fit instead of running the second
    threads.clear()
    late_fit = MRMR(**kw).fit(X, y)
    assert threads == ["MainThread"], threads
    assert list(early_fit.get_feature_names_out()) == list(late_fit.get_feature_names_out())
