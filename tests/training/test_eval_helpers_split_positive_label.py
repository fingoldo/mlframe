"""Per-split positive-rate suffix uses the train positive label for non-0/1 targets."""

import numpy as np

from mlframe.training._eval_helpers import _append_split_rate_suffix, _train_positive_label


def test_train_positive_label_is_the_train_max() -> None:
    """The positive label is the largest train label; unreadable targets give None."""
    assert _train_positive_label(np.array([1, 2, 2, 1])) == 2
    assert _train_positive_label(None) is None
    assert _train_positive_label(np.array([])) is None


def test_split_without_positives_reads_zero_percent() -> None:
    """A {2} only split of a {2,3} target reads 0% positive, not 100%."""
    out = _append_split_rate_suffix("m BTTR=40%", split_name="val", target=np.array([2, 2, 2, 2]), positive_label=3)
    assert "BTTR/BTV=40%/0%" in out


def test_without_label_falls_back_to_split_max() -> None:
    """Omitting the label keeps the legacy split-max behaviour."""
    out = _append_split_rate_suffix("m BTTR=40%", split_name="val", target=np.array([2, 2, 2, 2]))
    assert "40%/100%" in out
