"""The honest-null spec of a supervised MDLP fit, built on a side thread while the categorisation runs.

``build_honest_spec`` reads the raw frame and the target only, but it needs the column order the categorisation returns, so it ran after it: 4.0 s at
100000 x 10000 with the card idle, right after the categorisation's 7.9 s at 46% card and 30% host use. The order is predicted from the frame's dtypes (the
numeric columns in frame order, then the categorical ones, as ``categorize_dataset`` lays them out) and the spec is built beside the categorisation; the hook
takes it only when the categorisation's own column list equals the prediction, and builds it afresh otherwise."""
from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

_CATEGORICAL_KINDS = ("category", "object", "string", "bool")


def honest_spec_args(self: Any, binning: Any, binning_kwargs: Any, y_raw: np.ndarray) -> "tuple[np.ndarray, int, str] | None":
    """``(target the spec reads, max_depth, method)`` when the njit chain covers this binning (plain or validated MDLP without other kwargs), else ``None``.

    Only the plain 'mdlp' (fayyad_irani) strategy with no extra kwargs is covered by the njit chain, whose identity with ``categorize_dataset`` was verified on
    continuous columns; other strategies keep the categorise-per-permutation path. ``mdlp_fast_mode=False`` is the production default, so spelling it out selects
    the same categorisation; only ``True`` (the depth-capped path) is outside the chain."""
    from ._binning import _validated_target_classes

    kw_keys = set((binning_kwargs or {}).keys())
    scheme = binning.scheme
    fast_mode_off = not bool((binning_kwargs or {}).get("mdlp_fast_mode", False))
    if not (scheme in ("mdlp", "mdlp_validated") and kw_keys <= {"max_depth", "max_adaptive_nbins", "mdlp_fast_mode"} and (fast_mode_off or kw_keys <= {"max_depth", "max_adaptive_nbins"})):
        return None
    validated = scheme == "mdlp_validated"
    # The validated strategy bins against at most 64 target classes: a target with more distinct values is first cut into 64 quantile classes (mdlp_bin_edges_oos_validated). The class of a row
    # does not depend on the row order, so the permuted target's classes are the permuted classes of the observed target and the null can run on those.
    y_spec = _validated_target_classes(y_raw) if validated else y_raw
    if y_spec is None:
        return None
    return y_spec, int((binning_kwargs or {}).get("max_depth", 8)), "oos" if validated else "mdlp"


def predicted_categorized_columns(frame: Any) -> "list | None":
    """The column list ``categorize_dataset`` returns for the pandas ``frame`` (numeric columns in frame order, then the categorical ones), or ``None`` for another frame type."""
    if not hasattr(frame, "select_dtypes") or not hasattr(frame, "head"):
        return None
    numeric = frame.head(5).select_dtypes(exclude=_CATEGORICAL_KINDS).columns.values.tolist()
    categorical = frame.select_dtypes(include=_CATEGORICAL_KINDS).columns.values.tolist()
    return [*numeric, *categorical]


class EarlyHonestSpec:
    """A spec being built on a side thread for a predicted column list; :meth:`take` hands it over when the real column list matches. Construction starts building the spec of ``frame``
    over ``cols`` with ``args`` (from :func:`honest_spec_args`)."""

    def __init__(self, frame: Any, cols: list, args: "tuple[np.ndarray, int, str]") -> None:
        self.cols = cols
        self.args = args
        self._result: Any = None
        self._error: Optional[Exception] = None
        self._thread = threading.Thread(target=self._run, args=(frame,), name="mlframe-honest-spec-early", daemon=True)
        self._thread.start()

    def _run(self, frame: Any) -> None:
        """Build the spec; an error is kept for :meth:`take`, which then lets the caller build it again (and see the error there)."""
        from mlframe.feature_selection.filters._honest_spec import build_honest_spec

        y_spec, max_depth, method = self.args
        try:
            self._result = build_honest_spec(X=frame, cols=list(self.cols), y_raw=y_spec, max_depth=max_depth, method=method)
        except Exception as exc:  # best-effort: the caller builds the spec on its own thread instead, where the same error surfaces
            logger.debug("early honest spec failed (%r); the hook builds it again", exc)
            self._error = exc

    def wait(self) -> None:
        """Wait for the side thread (the categorisation failed: the fit stops, and no build is left running beside what follows)."""
        if self._thread is not None:
            self._thread.join()

    def take(self, cols: Any, args: "tuple[np.ndarray, int, str]") -> "tuple[bool, Any]":
        """``(True, spec)`` when the spec was built for ``cols`` and ``args`` without an error, else ``(False, None)``; waits for the side thread either way, so two builds never run at once."""
        self.wait()
        same = list(cols) == self.cols and args[1:] == self.args[1:] and np.array_equal(args[0], self.args[0])
        if not same or self._error is not None:
            return False, None
        return True, self._result

    def __getstate__(self) -> dict:
        """A pickle waits for the build and keeps its outcome, not the thread."""
        self.wait()
        return {**self.__dict__, "_thread": None}

    def __setstate__(self, state: dict) -> None:
        """Restore a finished build: :meth:`take` reads the kept outcome without a thread to wait for."""
        self.__dict__.update(state)


def start_early_honest_spec(self: Any, binning: Any, binning_kwargs: Any, frame: Any, y_raw: Any) -> "EarlyHonestSpec | None":
    """Start the spec of a supervised MDLP fit on a side thread when the njit chain covers it and the column order can be predicted; ``None`` otherwise (the hook builds it as before)."""
    if y_raw is None or not binning.supervised:
        return None
    args = honest_spec_args(self, binning, binning_kwargs, np.asarray(y_raw))
    if args is None:
        return None
    cols = predicted_categorized_columns(frame)
    if not cols:
        return None
    return EarlyHonestSpec(frame, cols, args)
