"""Regression tests for audit 01-F4..F13: the calibration benchmark scripts call shipped code and state their models correctly."""

import os

import numpy as np

_BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "calibration", "_benchmarks")


def _text(name):
    """Source of one bench script."""
    return open(os.path.join(_BENCH, name), encoding="utf-8").read()


def test_eci_bench_calls_the_shipped_function():
    """01-F4: the Miller-Madow bench measures ``entropy_calibration_index`` itself."""
    from mlframe.calibration._benchmarks.bench_eci_miller_madow import _eci_mm, _eci_plugin
    from mlframe.calibration.quality import entropy_calibration_index

    pit = np.random.default_rng(0).uniform(size=300)
    assert _eci_mm(pit, 10) == entropy_calibration_index(pit, 10, miller_madow=True)
    assert _eci_plugin(pit, 10) == entropy_calibration_index(pit, 10, miller_madow=False)


def test_per_class_bench_samples_in_one_pass_and_writes_nothing_by_default():
    """01-F6/F7: inverse-CDF labels come from ``pt``'s own distribution, and the JSON goes to stdout unless ``--out`` is given."""
    from mlframe.calibration._benchmarks.bench_per_class_method_isotonic_vs_sigmoid import _scenario

    s, y = _scenario("noisy", np.random.default_rng(0), 3000, 4)
    assert s.shape == (3000, 4) and set(np.unique(y)) <= {0, 1, 2, 3} and len(np.unique(y)) == 4
    assert "(out / " not in _text("bench_per_class_method_isotonic_vs_sigmoid.py") and "mkdir" not in _text("bench_per_class_method_isotonic_vs_sigmoid.py")


def test_docs_state_the_real_models():
    """01-F5/F8/F10/F11: stale premise, evidence gap, int32 arithmetic and the unbacked gate claim are corrected."""
    assert 'method="sigmoid"' in _text("bench_per_class_method_isotonic_vs_sigmoid.py")
    assert "NOT a measurement of parallel vs serial" in _text("bench_compare_postcalibrators_parallel.py")
    ram = _text("bench_resample_index_ram_chunked.py")
    assert "int32" in ram and "full_bytes = 4 * n_bootstrap * n" in ram
    assert "not gated" in _text("bench_ece_debiased_equal_mass.py")


def test_normalize_bench_compares_the_label_arrays():
    """01-F13: identity covers the normalised labels, not only the ECE scalar."""
    assert "np.array_equal(_old_normalize_f64(yi), _normalize_binary_labels(yi))" in _text("bench_normalize_binary_labels_f64.py")
