"""Let CatBoost build a Pool from a polars frame with Categorical columns on polars 2.

CatBoost's compiled Pool constructor reads the labels of a polars Categorical column through ``Series.cat.get_categories()``, which polars 2
removed; it raises ``AttributeRemovedError`` before any training starts. Enum and String columns do not take that path, so the Categorical
columns of the frame are declared as Enum over their own values (the same remap the pandas bridge applies) before the Pool is built.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import logging
import sys
from typing import Any

logger = logging.getLogger(__name__)

_MARKER = "_mlframe_polars2_categorical_shim"


def polars_lacks_get_categories() -> bool:
    """True when the installed polars no longer has ``Series.cat.get_categories`` (polars 2)."""
    try:
        import polars as pl
    except ImportError as _exc:
        logger.debug("polars_lacks_get_categories fell back to its default after %s", type(_exc).__name__)
        return False
    return not hasattr(pl.Series(["a"], dtype=pl.Categorical).cat, "get_categories")


def install_catboost_polars2_shim() -> bool:
    """Wrap ``catboost.Pool.__init__`` once so a polars frame passed as ``data`` has its Categorical columns turned into Enum; returns whether it is installed."""
    if not polars_lacks_get_categories():
        return False
    try:
        import catboost
        import polars as pl
    except ImportError as _exc:
        logger.debug("install_catboost_polars2_shim fell back to its default after %s", type(_exc).__name__)
        return False
    pool_cls = getattr(catboost, "Pool", None)
    if pool_cls is None:
        return False
    if pool_cls.__dict__.get(_MARKER, False):
        return True
    orig_init = pool_cls.__init__

    def _init_with_enum_columns(self: Any, data: Any = None, *args: Any, **kwargs: Any) -> None:
        """Pool constructor that first remaps the Categorical columns of a polars ``data`` frame."""
        if isinstance(data, pl.DataFrame):
            from mlframe.training.utils import _remap_polars_categoricals

            data = _remap_polars_categoricals(data)
        orig_init(self, data, *args, **kwargs)

    _init_with_enum_columns.__wrapped__ = orig_init  # type: ignore[attr-defined]
    pool_cls.__init__ = _init_with_enum_columns
    setattr(pool_cls, _MARKER, True)
    return True


class _PatchCatboostOnImport(importlib.abc.MetaPathFinder):
    """Meta-path finder that lets the normal finders load ``catboost`` and then installs the shim on the freshly executed module."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        """Spec of ``catboost`` from the remaining finders, with its loader wrapped so the shim is installed right after the module executes."""
        if fullname != "catboost":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def _exec_then_patch(module: Any) -> None:
            """Execute catboost as usual, then patch its Pool."""
            orig_exec(module)
            install_catboost_polars2_shim()

        loader.exec_module = _exec_then_patch  # type: ignore[method-assign]
        return spec


def install_catboost_polars2_shim_on_import() -> None:
    """Install the shim now if catboost is already imported, else the moment something imports it: importing catboost costs seconds, so loading
    ``mlframe.training`` must not do it (on polars 2 the eager install imported catboost in every process that touched training)."""
    if "catboost" in sys.modules:
        install_catboost_polars2_shim()
        return
    if not any(isinstance(f, _PatchCatboostOnImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchCatboostOnImport())
