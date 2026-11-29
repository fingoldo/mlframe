"""Regression test for audit 39-F72: the from_numpy bench no longer reports a strategy the code does not produce, and does not silence warnings process-wide."""

import warnings


def test_bench_runs_without_the_phantom_strategy_and_keeps_warnings_scoped(capsys):
    """Only the three honest strategies are printed, and the warning filter is restored afterwards."""
    from mlframe.training.neural._benchmarks import bench_torch_from_numpy as bench

    before = list(warnings.filters)
    bench.bench((200, 4), n_iter=2)
    out = capsys.readouterr().out
    assert "smart conditional" not in out and "non-writable direct" in out and "writable baseline" in out
    assert list(warnings.filters) == before
