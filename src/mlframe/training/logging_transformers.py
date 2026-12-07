"""Reusable resource-logging primitives for mlframe transformers and estimators.

Provides three levels of API for emitting uniform wall-time + ΔRSS log records
around sklearn-compatible ``fit`` / ``transform`` / ``fit_transform`` calls:

1. :func:`log_resources` — a function decorator.
2. :func:`log_methods` — a class decorator that stamps ``log_resources`` onto
   named methods in place.
3. :func:`wrap_with_logging` — an instance factory that returns a thin proxy
   forwarding attribute access to the underlying object while instrumenting
   the requested methods.

Every emitted ``LogRecord`` carries a structured ``extra`` payload with
``stage``, ``cls``, ``dt_s``, ``rss_mb`` and ``d_rss_mb`` — so downstream
handlers (JSON logger, MLflow metric callback, etc.) can filter / route.
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Iterable

import psutil
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.training.logging_transformers")


def log_resources(
    *,
    stage: str | None = None,
    level: int = logging.INFO,
    extra_factory: Callable[..., dict] | None = None,
) -> Callable[[Any], Any]:
    """Decorator logging wall-time and ΔRSS around the wrapped callable.

    Parameters
    ----------
    stage:
        Human label for the log record. Defaults to ``func.__qualname__``.
    level:
        Logging level (default ``logging.INFO``).
    extra_factory:
        Optional callable ``(self, *args, **kwargs) -> dict`` whose result is
        merged into the ``LogRecord.extra`` payload. Useful for adding
        dataset-shape metadata.
    """

    def decorator(func):
        """Wrap ``func`` (a bound method) with the wall-time/ΔRSS logging body."""
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            """Time and RSS-sample the call, log a structured record in ``finally`` so the record fires even on exception."""
            proc = psutil.Process()
            rss0 = proc.memory_info().rss / 1024**2
            t0 = time.perf_counter()
            try:
                return func(self, *args, **kwargs)
            finally:
                dt = time.perf_counter() - t0
                # wrap RSS read in try/except. psutil can raise
                # NoSuchProcess on zombie children / pool worker shutdown -- and a
                # raise in finally would mask the func() exception we just caught.
                try:
                    rss1 = proc.memory_info().rss / 1024**2
                except Exception as e:
                    log_throttle(logger, "logging_transformers.wrapper", logging.WARNING, "post-call RSS re-measurement failed: %s", e)
                    rss1 = None  # unknown, not zero: a 0 made the delta a large negative number (audit 28-F39)
                label = stage or func.__qualname__
                cls_name = type(self).__name__
                extra = {
                    "stage": label,
                    "cls": cls_name,
                    "dt_s": dt,
                    "rss_mb": rss1,
                    "d_rss_mb": None if rss1 is None else rss1 - rss0,
                }
                if extra_factory is not None:
                    try:
                        extra.update(extra_factory(self, *args, **kwargs))
                    except Exception:  # pragma: no cover - defensive
                        logger.debug("extra_factory raised; ignoring", exc_info=True)
                # Runs in ``finally``: with the post-call RSS unknown, ``rss1 - rss0`` would raise TypeError here and
                # mask the wrapped call's own exception, so the unknown case gets its own message.
                if rss1 is None:
                    logger.log(level, "[%s] %s: %.2fs, RSS unavailable", label, cls_name, dt, extra=extra)
                else:
                    logger.log(
                        level,
                        "[%s] %s: %.2fs, dRSS=%+.1f MB (now %.1f MB)",
                        label,
                        cls_name,
                        dt,
                        rss1 - rss0,
                        rss1,
                        extra=extra,
                    )

        return wrapper

    return decorator


def log_methods(*method_names: str, stage_prefix: str = "") -> Callable[[Any], Any]:
    """Class decorator applying :func:`log_resources` to named methods in place.

    Missing methods are silently skipped so the decorator is safe to use against
    classes that may or may not define every listed method (e.g. transformers
    without ``fit_transform``).
    """

    def decorator(cls):
        """Patch each named method of ``cls`` in place with its ``log_resources``-wrapped version."""
        for name in method_names:
            orig = getattr(cls, name, None)
            if orig is None:
                continue
            stage = f"{stage_prefix}.{name}" if stage_prefix else name
            setattr(cls, name, log_resources(stage=stage)(orig))
        return cls

    return decorator


class _LoggingProxy:
    """Thin forwarding proxy emitted by :func:`wrap_with_logging`.

    Forwards unknown attribute access to the wrapped instance via
    ``__getattr__`` so sklearn helpers (``get_params``, ``set_params``,
    ``clone``) keep working transparently.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: Any):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, name: str):
        # __getattr__ is only invoked when normal lookup fails, so this safely
        # delegates everything not defined on the proxy itself. An instance built without __init__ (deepcopy, pickle) has no _inner
        # yet, and reading it here recursed; refuse the slot name itself (audit 28-F40).
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"_LoggingProxy({self._inner!r})"


# Per-(inner-class, label, methods-tuple) proxy class cache. Building a fresh
# subclass on every wrap_with_logging() call leaks meta-class entries
# proportionally to the number of estimator constructions in a long-lived
# process (notebook kernel, daemonised serving worker). Same (cls, label,
# methods) signature always produces identical instrumented methods, so the
# subclass is safe to memoise.
#
# Concurrency + cap: OrderedDict + lock + LRU cap. Pre-fix dict had no lock so
# two joblib threads wrapping the same estimator type raced lines 159-177; both
# built fresh subclasses, both setattr, last writer won, the other thread instantiated
# a transient subclass already GC-unrooted from cache. Also no cap: in serving
# processes that hot-reload models the type() of the wrapped object changes per
# reload, so cache_key grows monotonically.
_PROXY_CLS_CACHE: "OrderedDict[tuple, type]" = OrderedDict()
_PROXY_CLS_CACHE_LOCK = threading.Lock()
_PROXY_CLS_CACHE_MAX = 128


def wrap_with_logging(
    obj: Any,
    *,
    stage: str | None = None,
    methods: Iterable[str] = ("fit", "transform", "fit_transform"),
) -> Any:
    """Return a proxy around ``obj`` that logs resources around ``methods``.

    Methods that don't exist on ``obj`` are skipped silently. Attribute access
    not covered by instrumentation is forwarded to the underlying instance.
    """

    label = stage or type(obj).__name__
    # Filter methods down to ones the inner object actually exposes so the
    # cache key reflects what was instrumented (not what was requested).
    instrumented = tuple(name for name in methods if getattr(obj, name, None) is not None)
    cache_key = (type(obj), label, instrumented)
    with _PROXY_CLS_CACHE_LOCK:
        ProxyCls = _PROXY_CLS_CACHE.get(cache_key)
        if ProxyCls is not None:
            # LRU touch: move existing entry to most-recent slot.
            _PROXY_CLS_CACHE.move_to_end(cache_key)
        else:
            # "__slots__": () -- without it, every dynamically-created subclass implicitly gets a
            # __dict__ in addition to the base class's slotted _inner, defeating the point of slots
            # (a small but unnecessary per-wrapped-instance memory overhead).
            ProxyCls = type("_LoggingProxy", (_LoggingProxy,), {"__slots__": ()})

            for name in instrumented:
                # Bind name per-iteration via default args to avoid the
                # classic lambda-in-loop late-binding pitfall.
                def _make(_name: str):
                    """Build a forwarding method bound to ``_name`` (captured as a default-free closure arg, not the loop variable)."""
                    def _call(self, *a, **kw):
                        """Delegate the call to the wrapped inner instance's method of the same name."""
                        return getattr(self._inner, _name)(*a, **kw)

                    _call.__name__ = _name
                    _call.__qualname__ = f"_LoggingProxy.{_name}"
                    return _call

                bound = _make(name)
                wrapped = log_resources(stage=f"{label}.{name}")(bound)
                setattr(ProxyCls, name, wrapped)
            _PROXY_CLS_CACHE[cache_key] = ProxyCls
            # Evict oldest if over cap. Cap is generous (128) so production paths that
            # wrap a fixed set of estimator types never see eviction churn; only the
            # pathological "wrap a freshly-built type() on every call" pattern is bounded.
            while len(_PROXY_CLS_CACHE) > _PROXY_CLS_CACHE_MAX:
                # evict-ok: a miss rebuilds the proxy class
                _PROXY_CLS_CACHE.popitem(last=False)

    return ProxyCls(obj)


__all__ = [
    "log_resources",
    "log_methods",
    "wrap_with_logging",
]
