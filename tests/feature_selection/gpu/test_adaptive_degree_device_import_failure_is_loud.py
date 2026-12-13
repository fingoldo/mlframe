"""A failed import of the adaptive-degree device path is a warning unless the device stack itself is missing.

The merge of two branches dropped ``MAX_CENTRE_DEGREE`` from ``hermite_fe.shared``; the device emission caught the ImportError and logged it at DEBUG, so every fit
built the winning columns on the host while nothing visible said why."""

from __future__ import annotations

import logging

from mlframe.feature_selection.filters._orthogonal_adaptive_degree_device import _import_failure_level


def test_a_name_this_package_no_longer_exports_is_a_warning():
    """An ImportError of one of the package's own names is logged at WARNING."""
    exc = ImportError("cannot import name 'MAX_CENTRE_DEGREE' from 'mlframe.feature_selection.filters.hermite_fe.shared'")
    assert _import_failure_level(exc) == logging.WARNING


def test_a_missing_cupy_stays_a_debug_line():
    """No cupy installed: the host path is the expected route, logged at DEBUG; a missing package module is still a warning."""
    assert _import_failure_level(ModuleNotFoundError("No module named 'cupy'", name="cupy")) == logging.DEBUG
    assert _import_failure_level(ModuleNotFoundError("No module named 'cupy.cuda'", name="cupy.cuda")) == logging.DEBUG
    assert _import_failure_level(ModuleNotFoundError("No module named 'mlframe.x'", name="mlframe.x")) == logging.WARNING


def test_the_names_the_device_emission_imports_resolve():
    """The constants the device emission reads from ``hermite_fe.shared`` are exported there."""
    from mlframe.feature_selection.filters.hermite_fe import shared

    assert isinstance(shared.MAX_CENTRE_DEGREE, int) and shared.MAX_CENTRE_DEGREE >= 1
    assert "MAX_CENTRE_DEGREE" in shared.__all__
