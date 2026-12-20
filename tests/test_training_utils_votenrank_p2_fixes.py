"""Regression tests for the p2-batch-15 audit findings (53-F2..F10, 54-F1, 54-F2)."""

from __future__ import annotations

import warnings

import numpy as np
import orjson
import pandas as pd
import pytest


def test_xgb_shim_constructor_callbacks_run_and_evals_result_filled() -> None:
    """53-F2/F3: constructor callbacks run, unsupported fit kwargs raise, evals_result_ is filled."""
    xgb = pytest.importorskip("xgboost")
    from mlframe.training.xgb_shim import XGBRegressorWithDMatrixReuse as R

    calls = []

    class CB(xgb.callback.TrainingCallback):
        """Counting callback."""

        def after_iteration(self, model, epoch, evals_log):
            """Count."""
            calls.append(epoch)
            return False

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("abc"))
    y = X["a"] * 2 + rng.normal(size=60) * 0.1
    m = R(n_estimators=4, callbacks=[CB()], tree_method="hist", device="cpu")
    m.fit(X, y, eval_set=[(X, y)])
    assert len(calls) == 4
    assert m.evals_result()
    with pytest.raises(TypeError):
        R(n_estimators=2).fit(X, y, base_margin=np.zeros(60))


def test_maturity_audit_ignores_nat_timestamp() -> None:
    """53-F4: one NaT timestamp does not flip the verdict."""
    from mlframe.training.targets.target_maturity_audit import audit_target_maturity

    ts = pd.date_range("2020-01-01", periods=400, freq="D").values.copy()
    y = np.linspace(1.0, 0.01, 400)
    base = audit_target_maturity(timestamps=ts, y=y)
    ts2 = ts.copy()
    ts2[100] = np.datetime64("NaT")
    assert audit_target_maturity(timestamps=ts2, y=y).verdict == base.verdict


def test_euclidean_buckets_nan_marker() -> None:
    """53-F5: the 'nan' marker never yields a NaN distance."""
    import math

    from mlframe.utils._param_oracle import _euclidean_buckets

    d = _euclidean_buckets({"n": 3.0, "cardinality_mean": "nan"}, {"n": 2.0, "cardinality_mean": 1.0})
    assert math.isfinite(d)
    assert _euclidean_buckets({"cardinality_mean": "nan"}, {"cardinality_mean": "nan"}) == 0.0


def test_param_oracle_global_fallback_not_dominated_by_small_n(tmp_path) -> None:
    """53-F6: the global fallback is a per-bucket vote, not the raw-fastest row of the smallest data."""
    from mlframe.utils._param_oracle import ParamOracle

    o = ParamOracle(str(tmp_path / "s"), param_space={"a": ["A", "B"]}, min_observations=1)
    ca, cb = orjson.dumps({"a": "A"}).decode(), orjson.dumps({"a": "B"}).decode()

    def row(bucket, combo, el):
        """Build a store row."""
        return {
            "fn_name": "f",
            "host": o.host,
            "fp_bucket_json": orjson.dumps({"n": bucket}).decode(),
            "param_combo_json": combo,
            "objective_json": orjson.dumps({"elapsed_s": el}).decode(),
            "n_obs": 1,
        }

    rows = [
        row(1, ca, 0.01),
        row(1, cb, 0.02),
        row(2, ca, 0.01),
        row(2, cb, 0.02),
        row(9, ca, 40.0),
        row(9, cb, 30.0),
        row(10, ca, 50.0),
        row(10, cb, 30.0),
        row(11, cb, 20.0),
        row(11, ca, 25.0),
    ]
    best = o._cross_bucket_best(rows, require_confident=True)
    assert orjson.loads(best["param_combo_json"]) == {"a": "B"}


def test_hash_array_summary_sees_interior_with_nan() -> None:
    """53-F7: interior changes are detected even when the column holds a NaN."""
    from mlframe.utils.disk_cache import hash_array_summary

    a = np.random.default_rng(0).normal(size=(1000, 3))
    a[5, 1] = np.nan
    b = a.copy()
    b[300:700, 1] = 7.0
    assert hash_array_summary(a) != hash_array_summary(b)


def test_numba_guard_absolute_imports(tmp_path) -> None:
    """53-F8: a callee reached through an absolute import invalidates the caller's stamp."""
    from mlframe.utils.numba_cache_guard import _stamps

    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "callee.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "caller.py").write_text("from top.mypkg.callee import X\nfrom numba import njit\n@njit(cache=True)\ndef f():\n    return 1\n", encoding="utf-8")
    s1 = _stamps(pkg)["caller"]
    (pkg / "callee.py").write_text("X = 2\n", encoding="utf-8")
    assert _stamps(pkg)["caller"] != s1


def test_install_filter_once_reinstalls_after_restore() -> None:
    """53-F9: the filter is re-installed after a catch_warnings exit removed it."""
    from mlframe.utils.warning_filters import install_filter_once

    msg = "w1201-batch15-unique"
    with warnings.catch_warnings():
        assert install_filter_once("ignore", message=msg)
    assert install_filter_once("ignore", message=msg)
    assert not install_filter_once("ignore", message=msg)
    with warnings.catch_warnings(record=True) as rec:
        warnings.warn(msg, stacklevel=2)
    assert not rec


def test_set_random_seed_large_seed_seeds_numpy() -> None:
    """53-F10: a seed >= 2**32 still seeds numpy deterministically."""
    from mlframe.utils.misc import set_random_seed

    set_random_seed(2**40)
    a = np.random.rand()
    set_random_seed(2**40)
    assert a == np.random.rand()


def test_votenrank_model_name_with_colon() -> None:
    """54-F1: a model name containing ':' survives parsing."""
    from mlframe.votenrank.utils import agreement_rate

    df = pd.DataFrame({"AM": ["1.00: org:model", "0.50: b"], "X": ["1.00: org:model", "0.50: b"]})
    assert agreement_rate(df, 1) == {"X": 1.0}


def test_shapley_binary_decided_once(monkeypatch) -> None:
    """54-F2: np.unique runs once for the default score_fn, not per evaluation."""
    import importlib

    sb = importlib.import_module("mlframe.votenrank.shapley_blend")

    rng = np.random.default_rng(0)
    y = (rng.random(200) > 0.5).astype(float)
    preds = rng.random((3, 200))
    calls = []
    real = np.unique

    def counting(*a, **k):
        """Count unique calls."""
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(sb.np, "unique", counting)
    sb.shapley_model_values(preds, y, n_permutations=5, score_subsample=None, rng=np.random.default_rng(1))
    assert len(calls) <= 3
