"""The bounded sink the pair screen writes its rejections into while ``MRMR(fe_rejection_ledger_pair_rows=K)`` is an integer (the default).

A wide pool rejects nearly every pair it screens: 499500 pairs at p=1000 filled the 500000-record ledger cap on their own, and the cap then dropped every later rejection of the fit
(the families after the screen, the end-of-fit passes). Kept as full rows they also made the ledger the bulk of a fitted model: 18 s of copying on an identity-cache hit at 100000 x 1000.

The sink counts the rejected pairs per ``(gate, reason, step)`` and keeps, for each such group, the ``K`` pairs nearest to their threshold (smallest ``|observed - threshold| / |threshold|``,
the earlier pair first on a tie) as :class:`PairRejection` rows. When the screen ends :func:`close_pair_rejection_sink` writes them into the ledger in screen order, adds one
``pair_rejections_unlisted`` row for each group that has pairs not listed, and adds the counts to ``fe_pair_rejection_counts_``. The rejections arrive in chunks, so memory stays at one
chunk plus ``K`` rows a group however many pairs the screen rejects.
"""

from __future__ import annotations

from operator import itemgetter
from typing import Any

import numpy as np

from ._fe_rejection_ledger import FE_REJECTION_LEDGER_CAP, PairRejection, _safe_float, record_fe_rejection, record_pair_rejection

SINK_ATTR = "_fe_pair_rejection_sink_"
COUNTS_ATTR = "_fe_pair_rejection_counts_"
DEFAULT_PAIR_ROWS = 1000
_CHUNK = 65536  # rejections held before a merge: about 10 MB of records, and a merge cost that the per-record append hides
_KEY = itemgetter(1, 4, 5)  # (gate, reason, step) of a PairRejection
_OBS = itemgetter(2)
_THR = itemgetter(3)


def _floats(values: Any, n: int) -> np.ndarray:
    """``values`` (``n`` numbers) as an array of Python-float precision; a value that is no number becomes NaN."""
    vals = list(values)
    try:
        # Intentional float64: the gap ranks values the ledger reports as Python floats
        return np.fromiter(vals, dtype=np.float64, count=n)
    except (TypeError, ValueError):  # best-effort: the per-value path below gives the same numbers, NaN only for a value that is no number
        # Intentional float64: the gap ranks values the ledger reports as Python floats
        return np.asarray([_safe_float(v) for v in vals], dtype=np.float64)


def _nearest(gap: np.ndarray, seq: np.ndarray, k: int) -> np.ndarray:
    """Positions of the ``k`` smallest ``gap`` values, the smaller ``seq`` first among equal gaps."""
    if len(gap) <= k:
        return np.arange(len(gap))
    return np.asarray(np.lexsort((seq, gap))[:k])


class PairRejectionSink:
    """Counts per ``(gate, reason, step)`` and the ``rows`` nearest misses of each group; see the module docstring."""

    __slots__ = ("chunk", "counts", "groups", "limit", "rows", "seq")

    def __init__(self, rows: int, chunk: int = _CHUNK) -> None:
        self.rows = max(0, int(rows))
        self.chunk: list = []
        self.limit = max(1, int(chunk))
        self.seq = 0  # screen position of the next rejection
        self.groups: dict = {}  # (gate, reason, step) -> (gaps, positions, records) of the kept rows
        self.counts: dict = {}  # (gate, reason, step) -> rejected pairs

    def add(self, record: PairRejection) -> None:
        """Take one rejection."""
        self.chunk.append(record)
        if len(self.chunk) >= self.limit:
            self.flush()

    def extend(self, records: list) -> None:
        """Take the rejections of ``records`` in order."""
        for i in range(0, len(records), self.limit):
            self.chunk.extend(records[i : i + self.limit])
            if len(self.chunk) >= self.limit:
                self.flush()

    def recorder(self, step: int, cols: Any) -> Any:
        """``reject(pair, gate, observed, threshold, reason)`` appending straight to the chunk (the pair loops call it once per rejected pair)."""
        chunk, limit, flush, new_record = self.chunk, self.limit, self.flush, tuple.__new__

        def reject(pair: Any, gate: str, observed: Any, threshold: Any, reason: str) -> None:
            """Take one rejection of ``pair``."""
            chunk.append(new_record(PairRejection, (pair, gate, observed, threshold, reason, step, cols)))
            if len(chunk) >= limit:
                flush()

        return reject

    def flush(self) -> None:
        """Count the held rejections and merge them into the kept rows of their groups (the chunk list is emptied in place: the recorders hold it)."""
        recs = self.chunk
        n = len(recs)
        if not n:
            return
        ids: dict = {}
        code = np.fromiter((ids.setdefault(k, len(ids)) for k in map(_KEY, recs)), dtype=np.int64, count=n)
        seq = np.arange(self.seq, self.seq + n, dtype=np.int64)
        self.seq += n
        gap = None
        if self.rows:
            obs, thr = _floats(map(_OBS, recs), n), _floats(map(_THR, recs), n)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                gap = np.abs(obs - thr) / np.maximum(np.abs(thr), np.finfo(thr.dtype).tiny)
            gap[~np.isfinite(gap)] = np.inf  # a NaN observed or threshold ranks after every finite miss
        for key, g in ids.items():
            idx = np.arange(n) if len(ids) == 1 else np.flatnonzero(code == g)
            self.counts[key] = self.counts.get(key, 0) + len(idx)
            if gap is None:
                continue
            idx = idx[_nearest(gap[idx], idx, self.rows)]
            self._merge(key, gap[idx], seq[idx], [recs[i] for i in idx.tolist()])
        recs.clear()

    def _merge(self, key: tuple, g_gap: np.ndarray, g_seq: np.ndarray, g_rec: list) -> None:
        """Merge the candidate rows ``g_rec`` (with their gaps and screen positions) of group ``key`` into its kept rows, keeping the ``rows`` nearest."""
        held = self.groups.get(key)
        if held is not None:
            g_gap, g_seq, g_rec = np.concatenate((held[0], g_gap)), np.concatenate((held[1], g_seq)), held[2] + g_rec
            keep = _nearest(g_gap, g_seq, self.rows)
            g_gap, g_seq, g_rec = g_gap[keep], g_seq[keep], [g_rec[i] for i in keep.tolist()]
        self.groups[key] = (g_gap, g_seq, g_rec)

    def extend_columns(
        self, pairs: Any, gate: np.ndarray, reason: np.ndarray, names: "tuple[tuple, tuple]", observed: np.ndarray, threshold: np.ndarray, step: int, cols: Any
    ) -> None:
        """Take ``len(gate)`` rejections in screen order given as columns: ``pairs[i]`` (any sequence), ``names[0][gate[i]]`` and ``names[1][reason[i]]`` the gate and reason,
        ``observed`` / ``threshold`` double arrays. The same counts and kept rows as :meth:`add` of their ``PairRejection`` records one by one, but a record is built only for a kept row
        (at most ``rows`` a group), so a screen of 500000 rejections builds about a thousand tuples instead of 500000."""
        self.flush()  # the held records come first in screen order
        n = len(gate)
        if not n:
            return
        seq = np.arange(self.seq, self.seq + n, dtype=np.int64)
        self.seq += n
        gates, reasons = names
        code = np.asarray(gate, dtype=np.int64) * len(reasons) + np.asarray(reason, dtype=np.int64)
        present, inverse, sizes = np.unique(code, return_inverse=True, return_counts=True)
        gap = None
        if self.rows:
            obs = np.asarray(observed, dtype=np.float64)  # Intentional float64: the gap ranks values the ledger reports as Python floats
            thr = np.asarray(threshold, dtype=np.float64)  # Intentional float64: the gap ranks values the ledger reports as Python floats
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                gap = np.abs(obs - thr) / np.maximum(np.abs(thr), np.finfo(thr.dtype).tiny)
            gap[~np.isfinite(gap)] = np.inf  # a NaN observed or threshold ranks after every finite miss
        order = np.argsort(inverse, kind="stable")  # the rows of each group, in screen order
        starts = np.concatenate(([0], np.cumsum(sizes)))
        for g, c in enumerate(present.tolist()):
            key = (gates[c // len(reasons)], reasons[c % len(reasons)], step)
            self.counts[key] = self.counts.get(key, 0) + int(sizes[g])
            if gap is None:
                continue
            idx = order[starts[g] : starts[g + 1]]
            idx = idx[_nearest(gap[idx], idx, self.rows)]
            new = tuple.__new__  # the recorder's own construction: no per-field namedtuple call
            o_l, t_l = observed[idx].tolist(), threshold[idx].tolist()
            recs = [new(PairRejection, (pairs[i], key[0], o, t, key[1], step, cols)) for i, o, t in zip(idx.tolist(), o_l, t_l)]
            self._merge(key, gap[idx], seq[idx], recs)

    def listed(self) -> list:
        """The kept rows of every group in screen order."""
        self.flush()
        held = [(int(s), r) for _g, seqs, recs in self.groups.values() for s, r in zip(seqs.tolist(), recs)]
        held.sort(key=itemgetter(0))
        return [r for _s, r in held]


def pair_rows_setting(mrmr_self: Any) -> "int | None":
    """``fe_rejection_ledger_pair_rows`` of the estimator: ``None`` (every pair a row) or a non-negative row count per group."""
    value = getattr(mrmr_self, "fe_rejection_ledger_pair_rows", DEFAULT_PAIR_ROWS)
    return None if value is None else max(0, int(value))


def open_pair_rejection_sink(mrmr_self: Any) -> "PairRejectionSink | None":
    """Route the pair screen's rejections into a new sink (``None``, and nothing routed, when every pair is to be a row or the estimator keeps no ledger)."""
    rows = pair_rows_setting(mrmr_self)
    if rows is None or getattr(mrmr_self, "_fe_rejection_records_", None) is None:
        return None
    sink = PairRejectionSink(rows)
    setattr(mrmr_self, SINK_ATTR, sink)
    return sink


def active_pair_rejection_sink(mrmr_self: Any) -> "PairRejectionSink | None":
    """The sink the pair screen is writing into, if one is open."""
    return getattr(mrmr_self, SINK_ATTR, None)


def close_pair_rejection_sink(mrmr_self: Any) -> None:
    """Write the open sink into the ledger: its kept rows in screen order (under the ledger cap), one ``pair_rejections_unlisted`` row per group with pairs not listed, and its counts into
    ``_fe_pair_rejection_counts_`` as ``{(gate, reason, step): (rejected, listed)}``. No-op without an open sink."""
    sink = mrmr_self.__dict__.pop(SINK_ATTR, None)
    if sink is None:
        return
    listed = sink.listed()
    records = getattr(mrmr_self, "_fe_rejection_records_", None)
    if records is not None and listed:
        cap_cfg = getattr(mrmr_self, "fe_rejection_ledger_cap", None)
        room = max(0, int(FE_REJECTION_LEDGER_CAP if cap_cfg is None else cap_cfg) - len(records))
        records.extend(listed[:room])
        for r in listed[room:]:  # past the cap (the sink is closed, so this reaches the ledger): the cap marker once, the rest dropped
            record_pair_rejection(mrmr_self, *r)
    counts = dict(getattr(mrmr_self, COUNTS_ATTR, None) or {})
    for key, rejected in sink.counts.items():
        held = sink.groups.get(key)
        n_listed = len(held[2]) if held is not None else 0
        prev = counts.get(key, (0, 0))
        counts[key] = (prev[0] + rejected, prev[1] + n_listed)
        if rejected > n_listed:
            gate, reason, step = key
            record_fe_rejection(
                mrmr_self,
                gate="pair_rejections_unlisted",
                candidate=f"<{rejected - n_listed} {gate} pairs not listed>",
                operator="pair",
                observed=rejected - n_listed,
                threshold=rejected,
                margin=float("nan"),
                step=step,
                reason=(
                    f"{gate}/{reason}: {rejected} pairs rejected, the {n_listed} nearest to the threshold listed; MRMR(fe_rejection_ledger_pair_rows=None) lists every pair"
                ),
            )
    setattr(mrmr_self, COUNTS_ATTR, counts)


def pair_rejection_counts_frame(counts: Any) -> Any:
    """``fe_pair_rejection_counts_``: one row per ``(gate, reason, step)`` group of the pair screen with its rejected and listed pairs."""
    import pandas as pd

    rows = [(g, r, int(s), int(n), int(k)) for (g, r, s), (n, k) in (counts or {}).items()]
    frame = pd.DataFrame(rows, columns=["gate", "reason", "step", "rejected", "listed"])
    return frame.astype({"step": np.int64, "rejected": np.int64, "listed": np.int64})
