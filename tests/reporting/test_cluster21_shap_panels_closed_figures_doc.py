"""Cluster 21 / 13 docstring pins (audit 2026-11-20, findings 21-F26 and 13-F30)."""

import inspect

from mlframe.feature_selection._benchmarks.kernel_tuning_cache import dispatch
from mlframe.reporting.charts import shap_panels


def test_shap_panels_documents_closed_figures():
    """21-F26: the render helper says its returned figures are closed."""
    assert "CLOSED" in inspect.getdoc(shap_panels._render_shap_figures)


def test_mi_backend_docstring_matches_the_njit_fallback():
    """13-F30: the dispatcher no longer claims a 75k/10k CUDA fallback that the code never takes."""
    doc = inspect.getdoc(dispatch.lookup_mi_classif_backend)
    assert "always returns it" in doc and "retired" in doc
    assert dispatch._fallback_mi_backend(10**7, 100) == "njit"
