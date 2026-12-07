"""The device chooser of the single-column credit test finds its tuner entry: asking it must not raise, and untuned it keeps the host."""

from mlframe.feature_selection.filters import _unary_credit_stats_gpu as G


def test_chooser_reads_the_module_spec_without_error():
    """``column_null_device_chosen`` reads ``_SPEC`` from its module at call time; a missing attribute used to turn every credit call into a logged failure."""
    assert hasattr(G, "_SPEC")
    assert G.column_null_device_chosen(1000) is False
