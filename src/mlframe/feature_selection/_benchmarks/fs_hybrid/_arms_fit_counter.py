"""Model-fit counting for the Phase-0 benchmark arms (the PRIMARY deterministic cost axis).

:class:`FitCounter` patches the `fit` of the estimator classes the wrapper selectors fan out over and tallies
every in-process call. Carved verbatim out of `_arms.py` so that module stays under the 1k-LOC budget; the
parent re-exports every name, so `from ._arms import FitCounter` keeps working.
"""

from __future__ import annotations

import importlib
import logging
import threading
from types import TracebackType
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------- fit counting
# `n_model_fits` is the PRE-REGISTERED PRIMARY cost axis, chosen because it is deterministic while
# wall-clock on this contended host is not. The wrapper arms -- rfecv, boruta, boruta-shap, shap-proxied --
# are precisely the arms whose cost the axis exists to measure, and precisely the arms whose underlying
# selector publishes no fit count: each of them fans an estimator out internally and reports only its
# selection. Reporting `None` there and letting `cost_table` skip the row hides the expensive arms from the
# cost table entirely, which is worse than useless -- a reader compares the cheap arms and concludes
# wrappers are free.
#
# So the count is MEASURED rather than asked for: the estimator classes these selectors fit are patched for
# the duration of `_compute` and every `fit` call is tallied. Verified applicable here because all four
# wrapper selectors fan out over THREADS (`RFECV._fit_outer_loop` uses `Parallel(prefer="threads")`,
# BorutaShap's sub-fit loop uses `backend="threading"`, ShapProxiedFS's fold loop uses `prefer="threads"`),
# so every fit happens in this process and is visible to the patch. A selector that fanned out over
# PROCESSES would under-count, which is why the tally is published with its method in `provenance` instead
# of as a bare number.
_COUNTED_ESTIMATORS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("sklearn.ensemble", ("RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor", "IsolationForest")),
    ("sklearn.ensemble", ("GradientBoostingClassifier", "GradientBoostingRegressor", "HistGradientBoostingClassifier", "HistGradientBoostingRegressor")),
    ("sklearn.linear_model", ("Ridge", "Lasso", "LogisticRegression", "LinearRegression", "SGDClassifier")),
    ("sklearn.dummy", ("DummyClassifier", "DummyRegressor")),
    ("lightgbm", ("LGBMClassifier", "LGBMRegressor")),
    ("xgboost", ("XGBClassifier", "XGBRegressor")),
    ("catboost", ("CatBoostClassifier", "CatBoostRegressor")),
)

#: `provenance["n_model_fits_source"]` values. Each one is a different claim about the same empty-looking
#: number, and they are never collapsed: a MEASURED zero means "this arm fits no model", while
#: `not_measured` means nobody counted.
FITS_SOURCE_COUNTED = "counted_in_process_estimator_fits"
FITS_SOURCE_DECLARED = "declared_by_the_adapter"
FITS_SOURCE_NOT_MEASURED = "not_measured"


def _resolve_counted_classes() -> Tuple[List[Type[Any]], List[str]]:
    """Import the estimator classes to instrument, returning `(classes, names_that_could_not_be_imported)`."""
    classes: List[Type[Any]] = []
    missing: List[str] = []
    for module_name, class_names in _COUNTED_ESTIMATORS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            missing.extend(f"{module_name}.{name}" for name in class_names)
            continue
        except Exception as exc:
            # An import that raises anything else would otherwise abort every arm's FitCounter.__enter__; treat it as missing and say why (11-F7).
            logger.warning("counted estimator module %s failed to import (%s); its classes are not instrumented.", module_name, exc)
            missing.extend(f"{module_name}.{name}" for name in class_names)
            continue
        for name in class_names:
            obj = getattr(module, name, None)
            if isinstance(obj, type) and callable(getattr(obj, "fit", None)):
                classes.append(obj)
            else:
                missing.append(f"{module_name}.{name}")
    return classes, missing


class FitCounter:
    """Context manager tallying every in-process estimator `fit` call made inside its body.

    Attributes:
        by_class: `{qualified class name: call count}`, populated on exit.
        missing: Estimator classes that could not be imported, so a reader can see the counter's blind spots.
    """

    def __init__(self) -> None:
        self.by_class: Dict[str, int] = {}
        self.missing: List[str] = []
        self._lock = threading.Lock()
        self._restore: List[Tuple[Type[Any], bool, Any]] = []

    def __getstate__(self) -> dict:
        """Pickle everything but the lock, which cannot be pickled."""
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore the entries and give the copy a fresh lock."""
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def total(self) -> int:
        """Total number of counted `fit` calls."""
        return int(sum(self.by_class.values()))

    @property
    def instrumented(self) -> bool:
        """True when at least one estimator class was successfully patched, i.e. the tally means something."""
        return bool(self._restore)

    def _wrap(self, cls: Type[Any], original: Any) -> Callable[..., Any]:
        """Build the counting replacement for one class's `fit`."""
        label = f"{cls.__module__.split('.')[0]}.{cls.__name__}"

        def counting_fit(estimator: Any, *args: Any, **kwargs: Any) -> Any:
            """Tally this call, then delegate to the estimator's real `fit`."""
            with self._lock:
                self.by_class[label] = self.by_class.get(label, 0) + 1
            return original(estimator, *args, **kwargs)

        return counting_fit

    def __enter__(self) -> "FitCounter":
        """Patch every resolvable estimator class's `fit` with a counting wrapper."""
        classes, self.missing = _resolve_counted_classes()
        for cls in classes:
            # Recorded as "was it in this class's OWN __dict__" so an inherited `fit` is removed rather than
            # pinned onto the subclass on exit, which would leave the class permanently shadowed.
            own = "fit" in cls.__dict__
            self._restore.append((cls, own, cls.__dict__.get("fit")))
            try:
                cls.fit = self._wrap(cls, cls.fit)
            except (AttributeError, TypeError):  # an immutable/extension type refuses the patch
                self._restore.pop()
        return self

    def __exit__(self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]) -> None:
        """Restore every patched `fit`, leaving no class permanently instrumented."""
        for cls, own, original in reversed(self._restore):
            if own:
                cls.fit = original
            else:
                try:
                    delattr(cls, "fit")
                except AttributeError:
                    pass
