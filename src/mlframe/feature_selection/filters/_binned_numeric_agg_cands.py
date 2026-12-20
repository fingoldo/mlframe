"""Candidate-column sources for the binned-aggregate redundancy gate.

The gate scores ``CMI(candidate; y | group, agg)`` for every Tier-1 survivor. Building each survivor's out-of-fold column on the HOST (a per-fold gather over
all n rows) and then uploading it again to bin it was the dominant cost of the stage at 1M rows, although most survivors are rejected and their host
columns are never used. :class:`DeviceOofCandidates` rebuilds the out-of-fold columns on the device in small chunks (the same builder the Tier-1 device
gate uses), bins them there and hands resident codes to the CMI scorers; the host columns are then built only for the pairs the gate KEEPS.
:class:`HostCandidates` is the unchanged host route over an already-built frame.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging

from mlframe.utils.log_throttle import log_throttle
from typing import Any, Optional
from collections.abc import Sequence

import numpy as np
from mlframe._finite import all_finite
import pandas as pd

from ._fe_usability_signal import _crit_np_dtype

logger = logging.getLogger(__name__)

# Out-of-fold columns held on the device at once: 16 columns of 1M float64 rows is 128 MB.
_CHUNK_COLS = 16
# Device bytes of binned candidate chunks kept for the second pass over the candidates.
_CODES_CACHE_BYTES = 256 * 1024 * 1024


class HostCandidates:
    """Candidates read from an already-built host frame. Construction wraps *feat_df*; *quantile_bin* is the host binner, *candidate_codes* picks the
    resident or host binning for one column."""

    def __init__(self, feat_df: pd.DataFrame, quantile_bin: Any, candidate_codes: Any) -> None:
        self._df = feat_df
        self._qbin = quantile_bin
        self._codes = candidate_codes
        self.names = list(feat_df.columns)
        self._chunk: "dict[tuple[str, int], Any]" = {}

    #: Candidate columns binned together by the host block binner (one radix-sort block instead of a quantile + searchsorted per column: 6 ms a 100000-row column).
    _BATCH_COLUMNS = 32

    def codes(self, name: str, nbins: int) -> Any:
        """Equi-frequency codes of the candidate *name* (resident under the strict-resident path). On the host path the codes of the next ``_BATCH_COLUMNS`` candidates are made in one block (equal to the per-column binner's)."""
        hit = self._chunk.get((name, nbins))
        if hit is not None:
            return hit
        col = self._df[name].to_numpy(dtype=_crit_np_dtype())
        try:
            from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

            resident = bool(fe_gpu_strict_resident_enabled())
        except Exception as exc:  # no probe: take the per-column path
            logger.warning("binned_numeric_agg: the strict-resident probe failed (%s: %s); taking the per-column path", type(exc).__name__, exc)
            resident = True
        if resident or not all_finite(col) or name not in self.names:
            return self._codes(col, nbins, self._qbin)
        from ._mi_greedy_cmi_fe import quantile_bin_columns

        i = self.names.index(name)
        names = self.names[i : i + self._BATCH_COLUMNS]
        block = stack_columns([col] + [self._df[nm].to_numpy(dtype=_crit_np_dtype()) for nm in names[1:]])
        self._chunk = {(nm, nbins): c for nm, c in zip(names, quantile_bin_columns(block, nbins, dtype=np.int64))}
        return self._chunk[(name, nbins)]


class DeviceOofCandidates:
    """Candidates rebuilt on the device from their recipes, chunk by chunk, never materialised on the host. Construction remembers the frame, the
    per-candidate recipe dicts and the OOF layout; nothing is built until a candidate is asked for."""

    def __init__(self, X: pd.DataFrame, raw: dict, names: Sequence[str], n_folds: int, random_state: int) -> None:
        self._X = X
        self._raw = raw
        self.names = list(names)
        self._n_folds = int(n_folds)
        self._random_state = int(random_state)
        self._pos = {nm: i for i, nm in enumerate(self.names)}
        self._chunk_start = -1
        self._chunk: Any = None
        self._codes_by_chunk: dict = {}
        self._codes_bytes = 0

    @classmethod
    def create(cls, X: pd.DataFrame, raw: dict, names: Sequence[str], n_folds: int, random_state: int) -> Optional["DeviceOofCandidates"]:
        """The device source, or ``None`` when cupy is unavailable or a recipe lacks the fields the device builder needs (the caller then keeps the host route)."""
        try:
            import cupy  # noqa: F401
        except ImportError as _exc:
            logger.debug("create fell back to its default after %s", type(_exc).__name__)
            return None
        for nm in names:
            r = raw.get(nm)
            if not r or any(k not in r for k in ("group_col", "agg_col", "edges", "global")):
                return None
        return cls(X, raw, names, n_folds, random_state)

    def _load_chunk(self, start: int) -> None:
        """Build the out-of-fold columns ``names[start:start + _CHUNK_COLS]`` on the device."""
        import cupy as cp

        from ._binned_numeric_agg_resident import binagg_fold_ids, build_binagg_oof_matrix_gpu

        specs = []
        for nm in self.names[start : start + _CHUNK_COLS]:
            r = self._raw[nm]
            specs.append({"name": nm, "group_col": r["group_col"], "agg_col": r["agg_col"], "stat": r.get("stat"), "edges": r["edges"], "global": r["global"]})
        fold_ids = binagg_fold_ids(len(self._X), self._n_folds, self._random_state)
        self._chunk = build_binagg_oof_matrix_gpu(cp, self._X, specs, fold_ids, self._n_folds)
        self._chunk_start = start

    def codes(self, name: str, nbins: int) -> Any:
        """Resident equi-frequency codes of the candidate *name*, binned on the device (an out-of-fold column is finite by construction): a read-only view into the cached chunk codes."""
        import cupy as cp

        from ._mi_greedy_cmi_fe_binning import _qbin_float_dtype
        from ._qbin_block_gpu import sync_free_qbin_codes_block

        i = self._pos[name]
        start = (i // _CHUNK_COLS) * _CHUNK_COLS
        key = (start, int(nbins))
        block = self._codes_by_chunk.get(key)
        if block is None:
            if self._chunk is None or self._chunk_start != start:
                self._load_chunk(start)
            # The whole chunk is binned with one sort (the redundancy gate asks for every column of it), the codes of the asked column are a row of the result.
            block = sync_free_qbin_codes_block(cp, cp.ascontiguousarray(self._chunk.T.astype(_qbin_float_dtype(), copy=False)), int(nbins))
            # The linear-usability pass asks for the codes of the rejected candidates again, chunk by chunk; the binned chunks are kept (codes are small ints) while they fit the cap, so
            # that pass does not rebuild and re-sort every out-of-fold chunk.
            if self._codes_bytes + int(block.nbytes) <= _CODES_CACHE_BYTES:
                self._codes_by_chunk[key] = block
                self._codes_bytes += int(block.nbytes)
        return block[i - start]  # a row view of the chunk's codes (no copy launch): the callers stack, shift and index it, none writes into it


def _release_device_caches() -> None:
    """Drop the fit-constant resident operand caches and the memory pool's cached blocks (both refill on demand)."""
    try:
        import cupy as cp

        from ._fe_resident_operands import clear_fe_resident_operands

        clear_fe_resident_operands()
        cp.get_default_memory_pool().free_all_blocks()
    except Exception as exc:
        logger.debug("releasing the device caches failed: %s", exc)


def device_born_candidates(fit_fn: Any, X: pd.DataFrame, y: Any, gsel: Sequence[str], asel: Sequence[str], stats: Sequence[str], nbins_base: int, n_folds: int, random_state: int, precap_pairs: Any, cap_names: Any, redundancy_gate: bool, reject_sink: Any) -> tuple:
    """Device-born candidate selection for the binned-aggregate family: fit RECIPES-ONLY (no host out-of-fold loop), run the Tier-1 MI gate on the device from those
    recipes, then hand back either a lazy device source for the redundancy gate or, when that is unavailable or switched off, the host columns of the survivors.

    Returns ``(state, raw, feat_df, device_candidates)``: ``state`` is ``"empty"`` (nothing survived: the caller returns the input unchanged), ``"unavailable"``
    (the device gate could not run: the caller takes the exact host path) or ``"ok"``."""
    _rec_df, raw = fit_fn(
        X, y, group_num_cols=gsel, agg_num_cols=asel, stats=stats, nbins_base=nbins_base, n_folds=n_folds, random_state=random_state,
        pairs=precap_pairs, recipe_only=True,
    )
    cand_names = cap_names(list(raw.keys()), raw) if raw else []
    if not cand_names:
        return "empty", raw, None, None
    survivor_list = None
    last_error: Optional[Exception] = None
    for attempt in (0, 1):
        try:
            from ._binned_numeric_agg_resident import local_mi_gate_binagg_resident

            survivor_list = local_mi_gate_binagg_resident(
                None, y, raw_X=X, recipes={nm: raw[nm] for nm in cand_names}, n_folds=n_folds, random_state=random_state, reject_sink=reject_sink,
                cand_cols=cand_names, n_rows=len(X),
            )
        except Exception as e:
            last_error = e
            logger.debug("device candidate-survivor pass failed: %s", e)
        if survivor_list is not None or attempt == 1:
            break
        # The pass declined (typically the device pool ran out of room on a card shared with the display): hand the fit-constant resident caches and the pool's cached blocks back and try once more
        # before the exact host path, which costs about ten times as much (70 s against 6 s at 100000 x 100).
        _release_device_caches()
    if survivor_list is None:
        log_throttle(logger, "binagg_device_gate_declined", logging.WARNING, "binned-aggregate device gate declined twice (last error: %r); scoring the candidates on the host (about ten times slower)", last_error)
        return "unavailable", None, None, None
    keep = set(survivor_list)
    survivors = [c for c in cand_names if c in keep]  # capped order, filtered to survivors
    if not survivors:
        return "empty", raw, None, None
    # The redundancy gate scores device-rebuilt out-of-fold columns and rejects most survivors, so their host columns are never needed: the caller builds
    # them only for the pairs the gate keeps. Without the gate, or without a device source, build them for every survivor now.
    dev = DeviceOofCandidates.create(X, raw, survivors, n_folds, random_state) if redundancy_gate else None
    if dev is not None:
        return "ok", raw, None, dev
    # Host OOF for the survivor pairs only (bit-identical values). The pair-restricted fit may emit sibling stats of a survivor's pair, so keep exactly the
    # survivor columns, in survivor order.
    surv_pairs = {(raw[nm]["group_col"], raw[nm]["agg_col"]) for nm in survivors}
    feat_df, _ = fit_fn(
        X, y, group_num_cols=gsel, agg_num_cols=asel, stats=stats, nbins_base=nbins_base, n_folds=n_folds, random_state=random_state, pairs=surv_pairs,
    )
    have = set(feat_df.columns)
    feat_df = feat_df[[c for c in survivors if c in have]]
    if feat_df.shape[1] == 0:
        return "empty", raw, None, None
    return "ok", raw, feat_df, None
