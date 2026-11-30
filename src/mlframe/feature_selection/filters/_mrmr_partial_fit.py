"""Layer 53 — incremental / streaming refit support for ``MRMR``.

The public ``MRMR.partial_fit(X_new, y_new)`` method is implemented as a
module-level function ``partial_fit`` taking ``self`` as the first argument
and bound onto the class at the bottom of ``mrmr.py``. Living in a sibling
module avoids pushing the 1700+ LOC parent module past the 1.8k line limit.

DESIGN
------
- First call: equivalent to ``self.fit(X_new, y_new)`` (initialise both the
  fitted state and the per-instance buffer).
- Subsequent calls:
    * append the new (X, y) to a per-instance buffer
    * apply rolling-window truncation when ``partial_fit_window`` is set
    * defer a full refit until at least ``partial_fit_min_recompute`` rows
      have been observed since the last refit
    * when a refit triggers, run ``self.fit`` over the buffered data with
      decay-weighted ``sample_weight`` reflecting recency

MEMORY: set ``partial_fit_window`` for long streams. With ``partial_fit_window=None`` the buffer grows UNBOUNDED - every
call does ``pd.concat([buffer, new_batch])``, which copies the WHOLE accumulated buffer each time (O(total rows) per call,
O(total^2) over the stream). On an endless stream this eventually exhausts RAM (the 100GB-frame rule applies: an unbounded
in-memory buffer cannot fit a frame larger than host memory). A finite ``partial_fit_window`` caps the buffer to the most
recent ``window`` rows, bounding both peak memory and per-call copy cost.

DECAY SEMANTICS
---------------
``partial_fit_decay`` in ``[0, 1]``:

- ``0.0`` (default): no decay — every buffered row weighs equally. The
  effective behaviour is "extend train data, partial recompute".
- ``1.0``: full re-weight on the new batch — historical buffer rows are
  weighted to zero (clamped to a tiny floor for numerical safety), so the
  resulting fit reflects only the most-recent batch.
- intermediate values: per-batch geometric decay. Batch ``k`` rows back
  (``k=0`` is the most recent) receive weight ``(1 - decay) ** k``. The
  resulting per-row weight vector is forwarded to ``self.fit`` via the
  existing ``sample_weight`` path, which already handles the weighted
  resample inside ``_maybe_resample_for_sample_weight``.

API CONTRACT
------------
- ``partial_fit`` returns ``self`` (sklearn convention).
- Pickling: the buffer + counters are persisted via ``__setstate__``
  defaults (added to ``mrmr.py``) so clone()ing a fitted instance and
  resuming ``partial_fit`` on it Just Works.
- Existing ``fit()`` is untouched; users who never call ``partial_fit``
  see no behavioural drift.
"""
from __future__ import annotations

import logging

from typing import Any, Sequence

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd

# Tiny floor on per-row weight to avoid zero-sum / all-zero degenerate
# sample_weight vectors when ``partial_fit_decay == 1.0`` after multiple
# batches; ``_maybe_resample_for_sample_weight`` rejects all-zero weights
# with ``"sample_weight sums to zero"``.
_WEIGHT_FLOOR = 1e-9


def _to_dataframe(X: Any) -> pd.DataFrame:
    """Normalise an X input to a pandas DataFrame so buffer concatenation
    is straightforward across mixed call sites (ndarray / DataFrame /
    polars). Keeps the original column names when available."""
    if isinstance(X, pd.DataFrame):
        return X
    try:
        import polars as _pl
        if isinstance(X, _pl.DataFrame):
            return X.to_pandas()
    except ImportError:
        pass
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = [f"f{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)  # copy-ok: the caller's array


def _to_series(y: Any) -> pd.Series:
    """Normalise a y input to a pandas Series.

    Multilabel/multi-target ``y`` (2-D, >1 column) is not yet supported by the incremental
    ``partial_fit`` streaming buffer (unlike ``fit``, which dispatches multi-output ``y`` to
    ``_fit_multioutput``) -- raises explicitly here rather than silently ``.ravel()``-flattening
    an ``(n, k)`` ndarray into ``n*k`` bogus single-target rows.
    """
    if isinstance(y, pd.Series):
        return y.reset_index(drop=True)
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(
                f"MRMR.partial_fit: multilabel/multi-target y is not supported by the incremental streaming "
                f"path; got a {y.shape[1]}-column DataFrame. Use fit() for multilabel/multi-output y."
            )
        return y.iloc[:, 0].reset_index(drop=True)
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] != 1:
        raise ValueError(
            f"MRMR.partial_fit: multilabel/multi-target y is not supported by the incremental streaming "
            f"path; got a 2-D array with shape {arr.shape}. Use fit() for multilabel/multi-output y."
        )
    return pd.Series(arr.ravel(), name="y")


def _decay_weights(batch_sizes: list[int], decay: float) -> np.ndarray:
    """Per-row weight vector for the concatenated buffer.

    ``batch_sizes`` is in insertion order (oldest first); the newest batch
    is the last entry. Batch ``k`` from the end gets weight
    ``(1 - decay) ** k`` clamped to ``_WEIGHT_FLOOR``.
    """
    if not batch_sizes:
        return np.asarray([], dtype=_crit_np_dtype())
    n_batches = len(batch_sizes)
    parts = []
    for idx, size in enumerate(batch_sizes):
        # idx=0 is the OLDEST batch, idx=n_batches-1 is the NEWEST.
        # Age (in batches, from the most recent) = n_batches - 1 - idx.
        age = n_batches - 1 - idx
        w = max((1.0 - float(decay)) ** age, _WEIGHT_FLOOR)
        parts.append(np.full(int(size), w, dtype=_crit_np_dtype()))
    return np.concatenate(parts) if parts else np.asarray([], dtype=_crit_np_dtype())


def _apply_rolling_window(
    X_buf: pd.DataFrame,
    y_buf: pd.Series,
    batch_sizes: list[int],
    window: int,
) -> tuple[pd.DataFrame, pd.Series, list[int]]:
    """Drop the oldest rows when the buffer exceeds ``window``. Also rolls
    the ``batch_sizes`` registry so decay weights line up with what's
    actually in the buffer post-truncation. Batches at the front are
    dropped or partially trimmed; the newest batch is always preserved."""
    n = len(X_buf)
    if n <= window:
        return X_buf, y_buf, batch_sizes
    drop = n - window
    # This single loop already correctly builds the
    # post-truncation batch-size registry - once drop_remaining hits 0, every subsequent iteration's
    # `drop_remaining >= size` check is False, so it falls through to `new_sizes.append(size - drop_remaining)`
    # with drop_remaining==0, i.e. appends the batch's FULL size unchanged. A second, essentially-identical
    # loop used to rebuild the same list from scratch (discarding this one), justified by a comment
    # ("walk again to pick up everything past the consumed prefix") that wasn't actually necessary.
    new_sizes: list[int] = []
    drop_remaining = drop
    for size in batch_sizes:
        if drop_remaining >= size:
            drop_remaining -= size
            # whole batch dropped
            continue
        # partial drop on this batch (or, once drop_remaining==0, the batch's unchanged full size)
        new_sizes.append(size - drop_remaining)
        drop_remaining = 0
    X_trimmed = X_buf.iloc[drop:].reset_index(drop=True)
    y_trimmed = y_buf.iloc[drop:].reset_index(drop=True)
    return X_trimmed, y_trimmed, new_sizes


def partial_fit(
    self,
    X_new: Any,
    y_new: Any,
    *,
    sample_weight: np.ndarray | None = None,
    classes: Sequence[Any] | None = None,
    **fit_params: Any,
) -> Any:
    """sklearn-compatible incremental fit.

    Parameters
    ----------
    X_new, y_new
        Batch of new training rows. Same shape / dtype conventions as
        ``fit``.
    sample_weight
        Optional per-row weights for the new batch. Combined multiplicatively
        with the decay weights computed against the buffer history.
    classes
        Accepted for sklearn API symmetry; not consumed (MRMR derives
        target classes internally from y at fit time).
    fit_params
        Forwarded verbatim to ``self.fit`` on the recompute step.

    Returns
    -------
    self
        The fitted estimator. ``support_`` reflects the most recent
        recompute; on calls that buffer without recomputing, ``support_``
        carries the prior state unchanged.
    """
    X_df = _to_dataframe(X_new)
    y_ser = _to_series(y_new)
    if len(X_df) != len(y_ser):
        raise ValueError(f"MRMR.partial_fit: X_new has {len(X_df)} rows but y_new has " f"{len(y_ser)} rows; they must match.")
    if len(X_df) == 0:
        raise ValueError("MRMR.partial_fit: X_new / y_new must be non-empty.")

    decay = float(getattr(self, "partial_fit_decay", 0.0) or 0.0)
    if not (0.0 <= decay <= 1.0):
        raise ValueError(f"MRMR.partial_fit_decay must be in [0, 1]; got {decay!r}.")
    min_recompute = int(getattr(self, "partial_fit_min_recompute", 100) or 0)
    window = getattr(self, "partial_fit_window", None)
    if window is not None:
        window = int(window)
        if window <= 0:
            raise ValueError(f"MRMR.partial_fit_window must be positive when set; got {window!r}.")
        if min_recompute > window:
            # The buffer can never hold more than ``window`` rows, so a larger threshold would still refit on ``window`` rows, just later than
            # the user expects. Use ``window`` for this call; the constructor parameter itself is left untouched.
            logging.getLogger("mlframe.feature_selection.filters.mrmr").warning(
                "MRMR.partial_fit: partial_fit_window=%d is smaller than partial_fit_min_recompute=%d, so the buffer can never reach the "
                "threshold; refitting every %d buffered rows instead",
                window, min_recompute, window,
            )
            min_recompute = window

    # Per-row caller weights are validated on EVERY call (a buffered-only batch too) and kept next to the buffers, so a refit weights each buffered row by its own weight.
    w_new = _validated_batch_weights(sample_weight, len(X_df))

    # First call -> initialise buffer + delegate to fit on the new batch.
    is_first = getattr(self, "_partial_fit_X_buffer_", None) is None or getattr(self, "_partial_fit_y_buffer_", None) is None
    if is_first:
        # Apply the rolling window even on the first call so callers that
        # ship a giant initial batch with a small window get the contracted
        # truncation (recency-first).
        batch_sizes = [len(X_df)]
        X_buf, y_buf = X_df.reset_index(drop=True), y_ser.reset_index(drop=True)
        if window is not None and len(X_buf) > window:
            X_buf, y_buf, batch_sizes = _apply_rolling_window(X_buf, y_buf, batch_sizes, window)
        w_buf = w_new[-len(X_buf) :]  # the rolling window keeps the trailing rows, so the weights follow
        self._partial_fit_X_buffer_ = X_buf
        self._partial_fit_y_buffer_ = y_buf
        self._partial_fit_w_buffer_ = w_buf
        self._partial_fit_batch_sizes_ = batch_sizes
        self._partial_fit_n_seen_ = len(X_buf)
        self._partial_fit_n_since_refit_ = 0
        # Run the full fit. Decay on a first call is moot (single batch), so the caller's weights (trimmed with the window) go straight through; None stays None.
        _fit_from_partial_fit(self, X_buf, y_buf, sample_weight=None if sample_weight is None else w_buf, **fit_params)
        return self

    # Subsequent call -> append, roll, possibly recompute.
    X_buf = self._partial_fit_X_buffer_
    y_buf = self._partial_fit_y_buffer_
    batch_sizes = list(getattr(self, "_partial_fit_batch_sizes_", [len(X_buf)]))

    # Reconcile column ordering: when the buffer has named columns and the
    # caller passes a positional ndarray, _to_dataframe will have assigned
    # generic ``f{i}`` names. Reuse the buffer columns when shapes match.
    if list(X_df.columns) != list(X_buf.columns) and X_df.shape[1] == X_buf.shape[1]:
        X_df = X_df.copy()
        X_df.columns = X_buf.columns

    # The batch is queued, not concatenated: re-concatenating the whole buffer on every call copied it again and again over many small batches (quadratic in the number
    # of batches). The queue is merged into the buffer once, when the rolling window needs the rows or the model is refitted.
    pending = list(getattr(self, "_partial_fit_pending_", None) or [])
    pending.append((X_df, y_ser))
    batch_sizes.append(len(X_df))
    n_rows = len(X_buf) + sum(len(x) for x, _ in pending)
    w_old = getattr(self, "_partial_fit_w_buffer_", None)
    if w_old is None or len(w_old) != n_rows - len(X_df):
        w_old = np.ones(n_rows - len(X_df), dtype=np.float64)  # legacy / out-of-sync state: earlier rows count as unweighted
    w_all = np.concatenate([w_old, w_new])

    if window is not None and n_rows > window:
        X_buf, y_buf = _merge_pending(X_buf, y_buf, pending)
        pending = []
        X_buf, y_buf, batch_sizes = _apply_rolling_window(X_buf, y_buf, batch_sizes, window)
        w_all = w_all[-len(X_buf) :]

    self._partial_fit_X_buffer_ = X_buf
    self._partial_fit_y_buffer_ = y_buf
    self._partial_fit_w_buffer_ = w_all
    self._partial_fit_pending_ = pending or None
    self._partial_fit_batch_sizes_ = batch_sizes
    self._partial_fit_n_seen_ = int(getattr(self, "_partial_fit_n_seen_", 0)) + len(X_df)
    self._partial_fit_n_since_refit_ = int(getattr(self, "_partial_fit_n_since_refit_", 0)) + len(X_df)

    if self._partial_fit_n_since_refit_ < min_recompute:
        # Below the recompute threshold; buffer-only update keeps support_
        # from the prior fit (which is the documented sklearn partial_fit
        # contract: caller may issue many small batches before observing
        # an updated model).
        return self

    X_buf, y_buf = _merge_pending(X_buf, y_buf, pending)
    pending = []
    self._partial_fit_X_buffer_ = X_buf
    self._partial_fit_y_buffer_ = y_buf
    self._partial_fit_pending_ = None

    # Recompute. Build sample_weight from decay; multiply by caller-supplied
    # weights when given (forwarded to the most-recent batch only, since
    # historic weights are not retained across calls).
    if decay > 0.0:
        weights = _decay_weights(batch_sizes, decay)
    else:
        weights = np.ones(len(X_buf), dtype=_crit_np_dtype())

    # Every buffered row keeps the weight its own batch came with (``w_all`` is aligned with the merged buffer).
    weights = weights * w_all.astype(weights.dtype, copy=False)

    self._partial_fit_n_since_refit_ = 0
    _fit_from_partial_fit(self, X_buf, y_buf, sample_weight=weights, **fit_params)
    return self


def _merge_pending(X_buf: pd.DataFrame, y_buf: pd.Series, pending: list) -> tuple[pd.DataFrame, pd.Series]:
    """The buffer with the queued batches appended, in one concatenation (the buffer itself when nothing is queued)."""
    if not pending:
        return X_buf, y_buf
    X_all = pd.concat([X_buf, *(x for x, _ in pending)], axis=0, ignore_index=True)
    y_all = pd.concat([y_buf, *(y for _, y in pending)], axis=0, ignore_index=True)
    return X_all, y_all


def _validated_batch_weights(sample_weight: Any, n_rows: int) -> np.ndarray:
    """The caller's per-row weights of one batch as a float64 vector of ``n_rows`` (ones when none were given); a wrong length raises."""
    if sample_weight is None:
        return np.ones(n_rows, dtype=np.float64)
    w = np.asarray(sample_weight, dtype=np.float64).ravel()
    if w.shape[0] != n_rows:
        raise ValueError(f"MRMR.partial_fit: sample_weight length {w.shape[0]} does not align with the new batch length {n_rows}.")
    return w


def _weight_trailing_batch(weights, sample_weight, batch_sizes, n_new_rows):
    """Multiply the newest batch's decay weights by the caller's ``sample_weight``, trimming the caller weights to the rows the rolling window kept."""
    sw_new = np.asarray(sample_weight, dtype=_crit_np_dtype()).ravel()
    kept_new = batch_sizes[-1]
    # The trailing-slice recovery below is only a legitimate
    # recovery when the CURRENT batch was actually truncated by the rolling window (kept_new < n_new_rows
    # - fewer rows survived than the caller's sample_weight covers). When no truncation occurred
    # (kept_new == n_new_rows, the common case with the default partial_fit_window=None), a length
    # mismatch is a genuine caller error: a too-LONG sample_weight used to be silently sliced
    # (`sw_new[-kept_new:]`) and misattributed to the wrong rows with zero warning, instead of raising
    # the same actionable error the too-short branch already gives.
    _window_truncated = kept_new < n_new_rows
    if sw_new.shape[0] != n_new_rows:
        if not _window_truncated:
            raise ValueError(f"MRMR.partial_fit: sample_weight length {sw_new.shape[0]} " f"does not align with the new batch length {n_new_rows}.")
        # New batch may have been partially truncated by the rolling
        # window. Trim sw_new to the surviving suffix of the new batch.
        if sw_new.shape[0] >= kept_new:
            sw_new = sw_new[-kept_new:]
        else:
            raise ValueError(f"MRMR.partial_fit: sample_weight length {sw_new.shape[0]} " f"does not align with the new batch length {n_new_rows}.")
    # Apply the caller weights to the trailing block (new batch survivors).
    n_new_kept = batch_sizes[-1]
    weights[-n_new_kept:] = weights[-n_new_kept:] * sw_new[-n_new_kept:]


def _fit_from_partial_fit(est, X, y, **kwargs):
    """Run ``fit`` on the streaming buffer, marked so ``fit`` does not treat it as an explicit refit that restarts the stream."""
    est._in_partial_fit_ = True
    try:
        est.fit(X, y, **kwargs)
    finally:
        est._in_partial_fit_ = False
