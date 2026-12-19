"""An integer class target with more classes than ``quantization_nbins`` keeps one code per class.

The target re-bin guard folded every target with more than ``quantization_nbins`` distinct values into that many quantile bins, a class target too: 24 classes of
``y = 6*a + 2*b + c`` (independent parts) became 10 bins, ``b``'s gain fell from 1.10 to 0.82 nats and ``c``, worth 0.34 nats, was never selected.
"""

import warnings

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters.mrmr import MRMR


def _parts(n: int = 4000, seed: int = 0) -> "tuple[pd.DataFrame, pd.Series, list[float]]":
    """Three independent parts of a 24-class target plus noise, and the information each part adds about y given the parts before it (nats)."""
    rng = np.random.default_rng(seed)
    a, b, c = rng.integers(0, 4, n), rng.integers(0, 3, n), rng.integers(0, 2, n)
    y = a * 6 + b * 2 + c * (rng.random(n) < 0.7)
    X = pd.DataFrame({"a": a, "b": b, "c": c, **{f"n{i}": rng.integers(0, 4, n) for i in range(5)}})

    def entropy(v: np.ndarray) -> float:
        """Plug-in entropy of the integer codes ``v``."""
        p = np.bincount(v) / v.size
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def mi(u: np.ndarray) -> float:
        """Plug-in MI of the integer codes ``u`` with y."""
        return entropy(u) + entropy(y) - entropy(u * 64 + y)

    want = [mi(a), mi(a * 3 + b) - mi(a), mi((a * 3 + b) * 2 + c) - mi(a * 3 + b)]
    return X, pd.Series(y, name="y"), want


def test_every_part_is_selected_with_its_full_information() -> None:
    """The screen picks the three parts in order of information, each with the information it adds given the earlier ones; no noise column is picked."""
    X, y, want = _parts()
    assert y.nunique() == 24
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, random_state=0, fe_max_steps=0).fit(X, y)
    log = [(str(p["name"]), float(p["gain"])) for p in sel._predictors_log_]
    assert [nm for nm, _g in log] == ["a", "b", "c"], log
    np.testing.assert_allclose([g for _nm, g in log], want, rtol=0, atol=0.01)


def test_a_float_target_is_still_quantile_binned() -> None:
    """A continuous target keeps the quantile re-bin: the screen still finds its driver."""
    rng = np.random.default_rng(1)
    n = 4000
    X = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    y = pd.Series(X["x"].to_numpy() + 0.3 * rng.normal(size=n), name="y")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = MRMR(verbose=0, random_state=0, fe_max_steps=0).fit(X, y)
    assert [str(p["name"]) for p in sel._predictors_log_][:1] == ["x"]
