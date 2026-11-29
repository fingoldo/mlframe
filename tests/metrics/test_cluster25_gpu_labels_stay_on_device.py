"""Regression test for audit 25-F35: cupy 0/1 labels are not copied to the host and back for every GPU AUC call."""

import numpy as np
import pytest


def test_zero_one_cupy_labels_are_returned_as_is_and_other_sets_are_mapped():
    """0/1 cupy labels come back as the same object; {-1, 1} labels are still mapped like the CPU path; host arrays stay on the host."""
    cp = pytest.importorskip("cupy")
    from mlframe.metrics._gpu_metrics import _gpu_binary_labels

    y = cp.asarray(np.array([0.0, 1.0, 1.0, 0.0]))
    assert _gpu_binary_labels(y) is y
    mapped = _gpu_binary_labels(cp.asarray(np.array([-1.0, 1.0, 1.0, -1.0])))
    assert isinstance(mapped, np.ndarray) and mapped.tolist() == [0.0, 1.0, 1.0, 0.0]
    host = _gpu_binary_labels(np.array([0, 1, 1]))
    assert isinstance(host, np.ndarray)
