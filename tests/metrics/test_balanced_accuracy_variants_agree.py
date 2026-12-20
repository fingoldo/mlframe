"""The standalone binary balanced accuracy and the classification-report kernel use the same present-class convention."""

import numpy as np
import pytest

from mlframe.metrics._core_precision_mape import fast_classification_report
from mlframe.metrics.classification import balanced_accuracy_binary


@pytest.mark.parametrize("y_true", [np.ones(10, dtype=np.int64), np.array([1, 1, 0, 0, 0, 1, 0, 1, 0, 0])])
def test_report_kernel_matches_standalone(y_true: np.ndarray) -> None:
    """A split with an absent class gets the same balanced accuracy from both entry points."""
    y_pred = y_true.copy()
    y_pred[0] = 1 - y_pred[0] if y_true.min() == 0 else y_pred[0]
    report = fast_classification_report(y_true, y_pred, nclasses=2)
    assert report[3] == pytest.approx(balanced_accuracy_binary(y_true, y_pred))
