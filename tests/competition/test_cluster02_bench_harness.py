"""Regression tests for audit 02-F2..F6: the competition benches profile only the function under test, with one shared harness."""

import glob
import os

import numpy as np

from tests._bench_ast import holds_text, imported_modules, parse_script

_BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "competition", "_benchmarks")


def test_setup_runs_outside_the_profiled_window(capsys):
    """02-F2: ``setup`` is called once, before profiling, and ``run_once`` receives its result."""
    from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main

    calls = {"setup": 0, "run": 0}

    def setup():
        """Count and return the inputs."""
        calls["setup"] += 1
        return [1, 2, 3]

    def run(inputs):
        """Count and sum the inputs."""
        calls["run"] += 1
        return sum(inputs)

    cprofile_main(run, setup)
    out = capsys.readouterr().out
    assert calls == {"setup": 1, "run": 2} and "wall time" in out
    assert "setup" not in out.split("wall time")[1].split("\n", 1)[1]  # the synthesis function is absent from the profile table


def test_no_script_keeps_private_profiling_boilerplate_or_a_second_sort_key():
    """02-F3/F5: no bench imports cProfile/pstats itself, and none sorts by ``cumtime``."""
    paths = glob.glob(os.path.join(_BENCH, "bench_*.py"))
    assert paths
    for path in paths:
        tree = parse_script(path)
        assert not {"cProfile", "pstats"} & imported_modules(tree), path
        assert not holds_text(tree, "cumtime"), path


def test_panel_generator_is_vectorised_and_persistent():
    """02-F6: the flip-sequence panel has the right shape, 0/1 values and a flip rate near the requested one."""
    from mlframe.competition._benchmarks.bench_panel_target_persistence import _make_persistent_panel

    group_ids, order, y = _make_persistent_panel(np.random.default_rng(0), 400, 50, flip_prob=0.02)
    assert y.shape == group_ids.shape == order.shape and set(np.unique(y)) <= {0.0, 1.0}
    flips = (np.diff(y.reshape(400, 50), axis=1) != 0).mean()
    assert 0.01 < flips < 0.03
