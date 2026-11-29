"""Regression test for audit 32-F27: the 1M-row profile harness builds its synthetic frame once, not twice."""

import pandas as pd


def test_the_frame_is_built_once_with_or_without_extras(monkeypatch):
    """One ``_make_synthetic_frame`` call in either branch, and the plain branch still trims to the effective row count."""
    from mlframe.training._benchmarks import _profile_fuzz_1m, _profile_fuzz_1m_run_suite as suite

    calls = []

    def fake(target_type, n_rows, seed=0, extra_targets=None, add_ts=False):
        """Record the call and return a small frame of ``n_rows`` rows."""
        calls.append((n_rows, bool(extra_targets), add_ts))
        return pd.DataFrame({"y": range(n_rows)})

    monkeypatch.setattr(_profile_fuzz_1m, "_make_synthetic_frame", fake)
    plain = suite._run_suite_profiled_gets_replaced_extras_needed([], False, "regression", 30, 0, 100)
    assert calls == [(100, False, False)] and len(plain) == 30
    calls.clear()
    extra = suite._run_suite_profiled_gets_replaced_extras_needed([("y2", "reg")], True, "regression", 30, 0, 100)
    assert calls == [(30, True, True)] and len(extra) == 30
