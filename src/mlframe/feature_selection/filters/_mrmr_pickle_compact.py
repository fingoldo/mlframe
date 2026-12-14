"""Shrink a fitted MRMR's pickle state without changing what ``transform`` produces.

Two fitted attributes made the pickle scale with the training rows although ``transform`` never reads them:

* ``_stability_replay_state_`` keeps up to ``MAX_STABILITY_REPLAY_ROWS`` rows of every candidate's bin codes as ``int32``. Bin codes are small non-negative integers, so
  they are stored in the narrowest unsigned dtype that holds them, zlib-compressed, and restored to ``int32`` on load: lossless, about 8x smaller.
* ``_produced_recipes_`` is the audit ledger of every recipe the FE stages produced, including the ones the screen dropped. A dropped recipe is read after the fit only for
  its name and kind (``fe_provenance_``, the family counts), but some kinds carry a copy of a training column (``rankgauss`` keeps the whole sorted column). The array
  payload of a dropped recipe is left out of the pickle; the recipes that reach the output (``_engineered_recipes_``) are pickled whole.

The fit's diagnostic logs (execution log, rejection records / ledger, provenance, family wall times) are repetitive dicts and frames: they are pickled as one
zlib-compressed blob each and restored on load, value for value.

Also, ``sufficient_summary_.residual`` (one float per training row, consumed inside the fit's FE loop) is left out, and the two equal parameter tuples of ``signature`` are
pickled as one object.
"""

from __future__ import annotations

import dataclasses
import pickle  # nosec B403 - re-reads only bytes this module wrote into the estimator's own pickle
import zlib
from typing import Any

import numpy as np

#: An ``extra`` array of a dropped recipe with more elements than this is left out of the pickle (fitted coefficients and small lookup tables stay).
_DROPPED_PAYLOAD_MAX_ELEMENTS = 256
#: ``extra`` key set on a dropped recipe whose array payload was left out, so a reader can tell it apart from a recipe that never had one.
PAYLOAD_STRIPPED_KEY = "payload_stripped_for_pickle"


class PackedCodes:
    """A non-negative integer code array stored narrowed and zlib-compressed; :meth:`unpack` gives back the original values and dtype."""

    __slots__ = ("blob", "dtype", "packed_dtype", "shape")

    def __init__(self, blob: bytes, shape: tuple, packed_dtype: str, dtype: str) -> None:
        self.blob, self.shape, self.packed_dtype, self.dtype = blob, shape, packed_dtype, dtype

    def __getstate__(self) -> tuple:
        return (self.blob, self.shape, self.packed_dtype, self.dtype)

    def __setstate__(self, state: tuple) -> None:
        self.blob, self.shape, self.packed_dtype, self.dtype = state

    def unpack(self) -> np.ndarray:
        """The original array (C-contiguous, original dtype)."""
        flat = np.frombuffer(zlib.decompress(self.blob), dtype=np.dtype(self.packed_dtype))
        return np.ascontiguousarray(flat.reshape(self.shape), dtype=np.dtype(self.dtype))


def _narrow_codes(a: Any) -> Any:
    """``a`` packed into the narrowest unsigned dtype that holds it, compressed, when it is a non-negative integer array; else ``a`` unchanged."""
    if not isinstance(a, np.ndarray) or a.dtype.kind not in "iu" or a.size == 0:
        return a
    lo, hi = int(a.min()), int(a.max())
    if lo < 0:
        return a
    dt = next((d for d in (np.uint8, np.uint16) if hi <= np.iinfo(d).max), None)
    if dt is None:
        return a
    narrow = np.ascontiguousarray(a, dtype=dt)
    return PackedCodes(zlib.compress(narrow.tobytes(), 6), tuple(a.shape), np.dtype(dt).str, a.dtype.str)


def _widen_codes(a: Any) -> Any:
    """Inverse of :func:`_narrow_codes`."""
    return a.unpack() if isinstance(a, PackedCodes) else a


def _map_replay(replay: dict, fn: Any) -> dict:
    """A copy of the replay state with ``fn`` applied to every code array (the live estimator's dict is never mutated)."""
    out = dict(replay)
    for key in ("cand_codes", "y_codes"):
        if key in out:
            out[key] = fn(out[key])
    rec = out.get("recipe_replay")
    if isinstance(rec, dict):
        out["recipe_replay"] = {nm: {k: (fn(v) if k.endswith("_codes") else v) for k, v in rs.items()} if isinstance(rs, dict) else rs for nm, rs in rec.items()}
    return out


def _strip_payload(recipe: Any) -> Any:
    """``recipe`` without its large ``extra`` arrays (a copy), or ``recipe`` itself when it has none."""
    extra = getattr(recipe, "extra", None)
    if not extra or not dataclasses.is_dataclass(recipe):
        return recipe
    big = [k for k, v in extra.items() if isinstance(v, np.ndarray) and v.size > _DROPPED_PAYLOAD_MAX_ELEMENTS]
    if not big:
        return recipe
    slim = {k: (None if k in big else v) for k, v in extra.items()}
    slim[PAYLOAD_STRIPPED_KEY] = tuple(big)
    return dataclasses.replace(recipe, extra=slim)  # type: ignore[type-var]


def _compact_row_sized_extras(state: dict) -> None:
    """Leave out ``sufficient_summary_.residual`` and share the equal parameter tuples of ``signature`` (both copies, never the live objects)."""
    verdict = state.get("sufficient_summary_")
    if dataclasses.is_dataclass(verdict) and not isinstance(verdict, type) and getattr(verdict, "residual", None) is not None:
        state["sufficient_summary_"] = dataclasses.replace(verdict, residual=None)
    sig = state.get("signature")
    if isinstance(sig, tuple) and len(sig) >= 2 and sig[-1] is not sig[-2] and isinstance(sig[-1], tuple) and sig[-1] == sig[-2]:
        state["signature"] = (*sig[:-1], sig[-2])


#: Read-only fit diagnostics that are stored compressed (each restored on load to an equal object).
_DIAGNOSTIC_ATTRS = ("fe_execution_log_", "_fe_rejection_records_", "fe_rejection_ledger_", "fe_provenance_", "fe_family_wall_")
#: A diagnostic smaller than this pickled is kept as is (compression would not pay for the wrapper).
_PACK_MIN_BYTES = 2048


class PackedObject:
    """One attribute value pickled and zlib-compressed; :meth:`unpack` gives back an equal object."""

    __slots__ = ("blob",)

    def __init__(self, blob: bytes) -> None:
        self.blob = blob

    def __getstate__(self) -> bytes:
        return self.blob

    def __setstate__(self, state: bytes) -> None:
        self.blob = state

    def unpack(self) -> Any:
        """The original value."""
        # The blob is a field of the estimator pickle being loaded, written by compact_pickle_state into that same stream:
        # loading it grants nothing the outer (caller-verified) load did not already execute.
        return pickle.loads(zlib.decompress(self.blob))  # nosec B301  # deserialize-ok: inner blob of the already-loaded estimator pickle


def _pack_diagnostics(state: dict) -> None:
    """Replace each large diagnostic attribute in ``state`` by its compressed pickle."""
    for key in _DIAGNOSTIC_ATTRS:
        val = state.get(key)
        if val is None or isinstance(val, PackedObject):
            continue
        raw = pickle.dumps(val, protocol=pickle.HIGHEST_PROTOCOL)
        if len(raw) >= _PACK_MIN_BYTES:
            state[key] = PackedObject(zlib.compress(raw, 6))


def compact_pickle_state(state: dict) -> None:
    """Pack the replay codes, strip the payload of dropped produced recipes and leave out row-sized diagnostics in ``state`` (a copy of ``__dict__`` about to be pickled)."""
    _compact_row_sized_extras(state)
    _pack_diagnostics(state)
    replay = state.get("_stability_replay_state_")
    if isinstance(replay, dict):
        state["_stability_replay_state_"] = _map_replay(replay, _narrow_codes)
    produced = state.get("_produced_recipes_")
    if produced:
        eng = state.get("_engineered_recipes_") or []
        kept = {str(getattr(r, "name", "")) for r in (eng.values() if isinstance(eng, dict) else eng)}
        state["_produced_recipes_"] = [r if str(getattr(r, "name", "")) in kept else _strip_payload(r) for r in produced]


def restore_pickle_state(state: dict) -> None:
    """Unpack the replay codes and diagnostics packed by :func:`compact_pickle_state` on load (stripped recipe payloads and the residual stay out)."""
    for key in _DIAGNOSTIC_ATTRS:
        if isinstance(state.get(key), PackedObject):
            state[key] = state[key].unpack()
    replay = state.get("_stability_replay_state_")
    if isinstance(replay, dict):
        state["_stability_replay_state_"] = _map_replay(replay, _widen_codes)
