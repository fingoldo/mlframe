"""Regression test for audit 42-F12: the votenrank benches share one profiling helper."""

import glob
import os

from tests._bench_ast import imported_modules, parse_script


def test_profile_block_prints_header_and_table(capsys):
    """The shared helper prints its header then a cumulative stats table."""
    from mlframe.votenrank._benchmarks._bench_shared import profile_block

    with profile_block(5, header="--- hdr ---"):
        sum(range(1000))
    out = capsys.readouterr().out
    assert out.startswith("--- hdr ---") and "function calls" in out


def test_no_bench_keeps_its_own_cprofile_block():
    """No votenrank bench script imports cProfile or pstats any more."""
    root = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "votenrank", "_benchmarks")
    paths = glob.glob(os.path.join(root, "bench_*.py"))
    assert paths
    for path in paths:
        assert not {"cProfile", "pstats"} & imported_modules(parse_script(path)), path
