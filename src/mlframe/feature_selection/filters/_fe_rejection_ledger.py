"""Per-gate FE REJECTION LEDGER (the rejection side of the Layer-54 provenance surface).

User-facing question this layer answers: "WHY was this engineered candidate dropped?". ``_mrmr_fe_provenance.py`` records the SURVIVING FE recipes (and - via
``_produced_recipes_`` - the produced-but-screened survivors with their origin). The FE pair / candidate search, however, runs every candidate through ~6 GATES
and SILENTLY discards the ones that miss; the session has repeatedly had to hand-instrument the search to recover which gate killed a given candidate and by how
much. This layer makes that self-diagnosing: for every candidate a gate kills, it records the candidate (operands + operator/kind), WHICH gate killed it, the
observed value, the threshold, and the MARGIN (how far it missed), plus the FE step index.

DESIGN
------
``fe_rejection_ledger_`` is a pandas DataFrame populated at the very end of ``fit()`` from the raw records appended to ``self._fe_rejection_records_`` during
the FE loop. One row per rejected candidate-per-gate. Columns:

- ``candidate``    : engineered-column name / pair label the gate rejected.
- ``operands``     : tuple-as-string of the source column names / indices.
- ``operator``     : the operator / transform / kind under test (``"pair"`` for the
                     pre-screen, the binary func name for the per-pair winner gate, etc.).
- ``gate``         : which gate killed it (one of ``FE_GATE_LABELS``).
- ``observed``     : the value the gate measured (ratio / CMI / pass-count / ...).
- ``threshold``    : the bar the candidate had to clear.
- ``margin``       : ``observed - threshold`` (negative => missed; for ratio gates this is
                     the additive gap, e.g. ``0.94 - 0.97 = -0.03``). NaN when not meaningful.
- ``reason``       : a short machine-readable reason string (gate sub-leg).
- ``step``         : the FE step index (0-based) the rejection happened in.

PURE ADDITIVE
-------------
This layer touches NO gate decision logic. Every record is built from values the gate ALREADY computed at its drop site (the ratio it compared, the floor it
compared against, the per-name diagnostics the CMI gate already returns, the per-recipe fold pass-counts the stability vote already counts). The ledger only
RECORDS - it never recomputes an MI, a permutation null, or a CMI. Cost is one ``list.append`` of a small dict per rejected candidate.

DEFAULT-ON, MEMORY-CAPPED
-------------------------
Every fitted MRMR carries ``fe_rejection_ledger_`` - there is no opt-in flag (mirrors ``fe_provenance_``). To bound memory on pathological wide frames (hundreds
of thousands of rejected pair candidates on very-wide-p fits) the raw record list is capped at ``FE_REJECTION_LEDGER_CAP`` records (or
``MRMR(fe_rejection_ledger_cap=...)`` when set on the instance); once the cap is hit further records are dropped and a single ``_capped`` marker row is recorded
so the truncation is never silent (per the no-silent-truncation rule). The default cap is 500k records (~100-200 MB worst case) so realistic fits, including
very-wide-p ones, keep the full ledger; raise it further via the constructor param if needed.

PAIR-SCREEN ROWS
----------------
The raw-pair screen rejects nearly every pair of a wide pool (499500 at p=1000, enough to fill the cap on its own). Its rejections are counted per (gate, reason, step) in
``fe_pair_rejection_counts_`` and only the ``MRMR(fe_rejection_ledger_pair_rows=1000)`` pairs of each group nearest to their threshold are listed, plus one
``pair_rejections_unlisted`` row per group that has more (see ``_fe_pair_rejection_sink``). ``fe_rejection_ledger_pair_rows=None`` lists every pair. A pair that is not listed has no
last gate in ``fe_provenance_``.
"""
from __future__ import annotations

import logging as _logging
from collections.abc import Callable
from typing import Any, Optional

import numpy as np
import pandas as pd
import itertools
import logging
import re
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from mlframe.utils.log_throttle import log_throttle

logger = _logging.getLogger("mlframe.feature_selection.filters.mrmr")


# Canonical gate labels. Public surface; tests pin the membership.
FE_GATE_LABELS = (
    "marginal_pair_mi_prescreen",  # gate 1: joint-MI prevalence ratio pre-screen (~1.05 / synergy 1.5)
    "order2_maxt_floor",  # gate 2: order-2/3 max-T permutation null floor on the joint MI
    "engineered_mi_prevalence",  # gate 6: best_mi / pair_mi vs fe_min_engineered_mi_prevalence (~0.97)
    "marginal_uplift_floor",  # gate 5: marginal-uplift / joint-recovery (abs-MAD) fallback floor
    "cmi_redundancy",  # gate 3: S5 conditional-MI redundancy gate
    "stability_vote",  # gate 4: cross-fold stability quorum vote
    "pair_partner_test",  # pair whose joint MI clears the maxT floor but whose weaker operand does not stand out among all partners in what it adds to the stronger one (the family-wise partner test)
    "operand_uplift_floor",  # gate: engineered MI must beat the larger operand by its permutation-null uplift bar
    "pair_family_maxt",  # pair winner that does not clear the family-wise permutation maximum over all of the pair's configurations
    "binagg_source_redundancy",  # binned-numeric-agg candidate dropped as redundant with its own source column
    "fast_search_cross_group_overmaterialization",  # fast-search cross-group candidate over the materialisation budget
    "gate_composite_overmaterialization",  # gate composite over the materialisation budget
    "offset_product_gain",  # offset-product candidate below the gain floor
    "oof_warp_gain",  # out-of-fold warp candidate below the gain floor
    "pair_candidate_generation",  # pair never proposed by candidate generation
    "row_stat_gain",  # row-statistic candidate below the gain floor
    "inert_leaf",  # pair candidate with a raw leaf that carries no information about it beyond its other leaves
    "dominated_by_operands",  # pair candidate that adds no information about the target beyond its other raw leaves
    "additive_fusion",  # two additively separable halves whose fusion does not beat the stronger half
    "residual_rescue_prune",  # residual rescue: a raw or engineered column without held-out gain given the rest of the selection
    "final_subsumption",  # end-of-fit pass: a column carrying no information beyond the compounds
    "raw_redundancy_drop",  # raw operand conditionally subsumed by a surviving engineered child
    "selection_compaction",  # end-of-fit selection compaction: an engineered column that was redundant, or replaced by another one the reason names
    "sir_additive_baseline",  # SIR direction whose MI does not beat the additive fit of its own source columns
    "family_failed",  # a whole FE family raised and the fit went on without its columns (the exception type and message are in ``reason``)
    "ledger_capped",  # synthetic marker: records dropped past the memory cap
    "pair_rejections_unlisted",  # synthetic marker: pairs of one pair-screen gate and reason counted but not listed (``fe_rejection_ledger_pair_rows``)
)


# Raw-record list memory cap (module-level fallback; override per-instance via ``MRMR(fe_rejection_ledger_cap=...)``). Realistic fits stay far below this; the cap
# only guards a pathological wide-frame fit from accumulating an unbounded ledger. When exceeded a single ``ledger_capped`` marker row is recorded so the
# truncation is visible (never silent).
FE_REJECTION_LEDGER_CAP: int = 500_000


# Ledger DataFrame schema. ``compute_fe_rejection_ledger`` returns an empty frame with this column order when there are no records, so downstream callers can
# ``.iterrows()`` without a column-existence check (mirrors the provenance helper).
_LEDGER_COLUMNS: tuple[str, ...] = (
    "candidate",
    "operands",
    "operator",
    "gate",
    "observed",
    "threshold",
    "margin",
    "reason",
    "step",
    "operand_names",
)


def _safe_float(value: Any) -> float:
    """Coerce to float; NaN on failure so a malformed record never raises at DataFrame build."""
    try:
        return float(value)
    except (TypeError, ValueError) as _exc:
        logger.debug("_safe_float fell back to its default after %s", type(_exc).__name__)
        return float("nan")


def _operands_str(operands: Any) -> str:
    """Stable stringification of the operand collection (sorted dicts not needed; preserve order)."""
    try:
        if operands is None:
            return "()"
        if isinstance(operands, (list, tuple)):
            return "(" + ", ".join(str(o) for o in operands) + ")"
        return str(operands)
    except Exception as e:
        log_throttle(logger, "_fe_rejection_ledger._operands_str", logging.WARNING, "_operands_str: could not stringify operand collection %r: %s", type(operands), e)
        return "<unstringifiable>"


_ADMISSION_COLUMNS: tuple[str, ...] = ("candidate", "operands", "operator", "stage", "observed", "best_mi", "pair_mi", "reason", "step", "operand_names")


def record_fe_admission(
    mrmr_self: Any, *, candidate: Any, operands: Any = None, operator: Any = None, stage: str = "pair_gate", observed: Any = float("nan"),
    best_mi: Any = float("nan"), pair_mi: Any = float("nan"), reason: str = "", step: int = -1,
) -> None:
    """Append ONE admission record (a candidate that passed the gates of ``stage``) to ``mrmr_self._fe_admission_records_``.

    The answer to "where did this column come from, and by how much did it pass": ``observed`` is the gate ratio (engineered MI over the pair's joint MI) and ``best_mi`` / ``pair_mi`` its
    two terms. Capped like the rejection list; swallows its own errors.
    """
    try:
        records = getattr(mrmr_self, "_fe_admission_records_", None)
        if records is None:
            records = []
            mrmr_self._fe_admission_records_ = records
        _cap_cfg = getattr(mrmr_self, "fe_rejection_ledger_cap", None)
        if len(records) >= int(FE_REJECTION_LEDGER_CAP if _cap_cfg is None else _cap_cfg):
            log_throttle(logger, "_fe_rejection_ledger.admission_cap", logging.WARNING, "MRMR FE admission ledger hit its record cap; further admitted candidates are not recorded.", max_count=1)
            return
        records.append(
            {
                "candidate": str(candidate), "operands": _operands_str(operands), "operator": (None if operator is None else str(operator)), "stage": str(stage),
                "observed": _safe_float(observed), "best_mi": _safe_float(best_mi), "pair_mi": _safe_float(pair_mi), "reason": str(reason), "step": int(step), "operand_names": "",
            }
        )
    except Exception as exc:  # pragma: no cover - instrumentation must never break the fit
        log_throttle(logger, "_fe_rejection_ledger.admission_failed", logging.WARNING, "MRMR FE admission ledger record failed (%s); skipping.", exc)


def drain_pair_records(mrmr_self: Any, records: Any, step: int) -> None:
    """Route the per-pair records of one FE chunk: admitted candidates to the admission list, every other record to the rejection ledger."""
    for rec in records or ():
        if rec.get("verdict") == "admitted":
            record_fe_admission(
                mrmr_self, candidate=rec.get("candidate"), operands=rec.get("operands"), operator=rec.get("operator"), stage=rec.get("stage", "pair_gate"),
                observed=rec.get("observed", float("nan")), best_mi=rec.get("best_mi", float("nan")), pair_mi=rec.get("pair_mi", float("nan")), reason=rec.get("reason", ""), step=step,
            )
        else:
            record_fe_rejection(
                mrmr_self, gate=rec["gate"], candidate=rec.get("candidate"), operands=rec.get("operands"), operator=rec.get("operator"),
                observed=rec.get("observed", float("nan")), threshold=rec.get("threshold", float("nan")), reason=rec.get("reason", ""), step=step,
            )


def record_raw_redundancy_drop(
    mrmr_self: Any, name: str, cmi: float, floor: float, excess: float, marginal_excess: float, subsumers: "Optional[list[str]]" = None
) -> None:
    """Ledger row for a raw operand the redundancy sweep dropped: ``observed`` is its debiased conditional excess, ``threshold`` the share of its own marginal excess it had to retain.

    ``subsumers`` (the engineered children the verdict rests on) are kept in ``_raw_redundancy_subsumers_``: when a later pass removes all of them, the verdict no longer holds."""
    if subsumers:
        held = dict(getattr(mrmr_self, "_raw_redundancy_subsumers_", None) or {})
        held[str(name)] = [str(s) for s in subsumers]
        mrmr_self._raw_redundancy_subsumers_ = held
    record_fe_rejection(
        mrmr_self, gate="raw_redundancy_drop", candidate=name, operator="raw", observed=excess, threshold=marginal_excess,
        reason=f"conditional MI {cmi:.5f} against permutation floor {floor:.5f}: subsumed by a surviving engineered child",
    )


def record_family_failure(mrmr_self: Any, family: str, exc: BaseException) -> None:
    """Record that the FE family ``family`` raised ``exc`` and the fit continued without its columns, as one ``family_failed`` row of the rejection ledger.

    A family that cannot run (out of memory, a device fault) otherwise leaves only a log line; the row makes the drop visible in ``fe_rejection_ledger_`` next to the candidates the gates
    rejected. Pure-record: the caller keeps its own log line and its own recovery."""
    record_fe_rejection(
        mrmr_self,
        gate="family_failed",
        candidate=f"<family {family}>",
        operator=family,
        reason=f"{type(exc).__name__}: {str(exc)[:200]}",
        step=int(getattr(mrmr_self, "_fe_steps_executed_", -1)),
    )


def record_fe_rejection(
    mrmr_self: Any,
    *,
    gate: str,
    candidate: Any,
    operands: Any = None,
    operand_names: str = "",
    operator: Any = None,
    observed: Any = float("nan"),
    threshold: Any = float("nan"),
    margin: Any = None,
    reason: str = "",
    step: int = -1,
) -> None:
    """Append ONE rejection record to ``mrmr_self._fe_rejection_records_``.

    Pure-record: never recomputes anything. ``margin`` defaults to ``observed - threshold`` when both are finite and ``margin`` is not supplied. Memory-capped: once
    the list reaches the effective cap (``mrmr_self.fe_rejection_ledger_cap`` if set, else module-default ``FE_REJECTION_LEDGER_CAP``) a single ``ledger_capped``
    marker is appended (so the cap is never silent) and subsequent records are dropped. Swallows its OWN errors - an instrumentation failure must never break the FE
    search.
    """
    try:
        records = getattr(mrmr_self, "_fe_rejection_records_", None)
        if records is None:
            records = []
            mrmr_self._fe_rejection_records_ = records
        # Configurable per-instance (``fe_rejection_ledger_cap``, default None -> module default). At very wide p (hundreds-of-thousands-of-columns use case) a fixed 50k
        # cap is reached after tens of thousands of ALREADY-expensive candidate evaluations, losing FE debugging visibility for the rest of the fit even though each
        # record is small (~200-400 bytes): raising the cap 10x costs low-single-digit-MB extra, cheap on any real host.
        _cap_cfg = getattr(mrmr_self, "fe_rejection_ledger_cap", None)
        effective_cap = int(FE_REJECTION_LEDGER_CAP if _cap_cfg is None else _cap_cfg)
        n = len(records)
        if n >= effective_cap:
            # Record the truncation EXACTLY once (no silent truncation), then stop appending.
            if n == effective_cap:
                records.append(
                    {
                        "candidate": "<ledger cap reached>",
                        "operands": "()",
                        "operator": None,
                        "gate": "ledger_capped",
                        "observed": float(effective_cap),
                        "threshold": float(effective_cap),
                        "margin": 0.0,
                        "reason": (f"rejection ledger reached its {effective_cap}-record cap; " "further rejected candidates are not recorded for this fit"),
                        "step": int(step),
                    }
                )
                logger.warning(
                    "MRMR FE rejection ledger hit its %d-record cap; further rejected " "candidates this fit are not recorded. "
                    "Raise via MRMR(fe_rejection_ledger_cap=...) if full-ledger visibility is needed on very wide pools.",
                    effective_cap,
                )
            return
        obs = _safe_float(observed)
        thr = _safe_float(threshold)
        if margin is None:
            mrg = obs - thr if (np.isfinite(obs) and np.isfinite(thr)) else float("nan")
        else:
            mrg = _safe_float(margin)
        records.append(
            {
                "candidate": str(candidate),
                "operands": _operands_str(operands),
                "operator": (None if operator is None else str(operator)),
                "gate": str(gate),
                "observed": obs,
                "threshold": thr,
                "margin": mrg,
                "reason": str(reason),
                "step": int(step),
                "operand_names": str(operand_names or ""),
            }
        )
    except Exception as exc:  # pragma: no cover - instrumentation must never break the fit
        log_throttle(logger, "_fe_rejection_ledger.rejection_failed", logging.WARNING, "MRMR FE rejection ledger record failed (%s); skipping.", exc)


class PairRejection(tuple):
    """A pair-screen rejection kept as raw values and written out as a ledger row only when the ledger is read. The screen of a wide pool rejects hundreds of thousands of pairs; formatting
    the candidate, operand and name strings of each as it happens took seconds of Python (about 25 us a record at 500000 x 1000) for rows nobody reads in most fits. A tuple subclass: building one
    is a single C call (an ``__init__`` assigning seven slots cost 2.6 us a record)."""

    __slots__ = ()

    def __new__(cls, pair: Any, gate: str, observed: Any, threshold: Any, reason: str, step: int, cols: Any) -> "PairRejection":
        return tuple.__new__(cls, (pair, gate, observed, threshold, reason, step, cols))

    def __getnewargs__(self) -> tuple:
        return tuple(self)

    def __deepcopy__(self, memo: dict) -> "PairRejection":
        """The record itself when it holds only immutable values; a record over one copy of its column-name list (the memo copies the list the records share once) when only that is
        mutable; else a record of deep copies. The generic path rebuilt each record from ``__reduce_ex__`` (18 s for the 500000 records of a cache hit at 100000 x 1000), and over a
        tuple of names it walked the tuple once per record (237 s): ``copy.deepcopy`` memoises no tuple it returns unchanged."""
        import copy

        if _scalar_pair_record(self):
            cols = self[6]
            if type(cols) is tuple:
                return self
            return tuple.__new__(PairRejection, (*self[:6], copy.deepcopy(cols, memo)))
        return tuple.__new__(PairRejection, tuple(copy.deepcopy(v, memo) for v in self))

    pair = property(lambda self: self[0])
    gate = property(lambda self: self[1])
    observed = property(lambda self: self[2])
    threshold = property(lambda self: self[3])
    reason = property(lambda self: self[4])
    step = property(lambda self: self[5])
    cols = property(lambda self: self[6])

    def as_row(self) -> dict:
        """The full ledger row (the dict ``record_fe_rejection`` would have appended for the same arguments)."""
        obs, thr = _safe_float(self.observed), _safe_float(self.threshold)
        mrg = obs - thr if (np.isfinite(obs) and np.isfinite(thr)) else float("nan")
        return {
            "candidate": str(self.pair), "operands": _operands_str(self.pair), "operator": "pair", "gate": str(self.gate), "observed": obs, "threshold": thr, "margin": mrg,
            "reason": str(self.reason), "step": int(self.step), "operand_names": "(" + ", ".join(str(self.cols[i]) for i in self.pair) + ")",
        }


def _scalar_pair_record(r: Any) -> bool:
    """True when every field of the :class:`PairRejection` ``r`` but its column names is immutable: its pair is a tuple and its observed and threshold are no arrays."""
    return type(r[0]) is tuple and not isinstance(r[2], np.ndarray) and not isinstance(r[3], np.ndarray)


def copy_ledger_records(records: list, memo: "dict | None" = None) -> list:
    """A copy of the raw ledger list that shares no mutable state with ``records``, every record deep-copied with ``memo`` (one for the list when not given): a
    :class:`PairRejection` is shared or rebuilt over one copy of the column-name list the records share (its ``__deepcopy__``), with no call into ``copy.deepcopy`` for the
    records of one list. ``copy.deepcopy`` of the whole list rebuilt every record: 18 s for the 500000 records of a cache-hit replay at 100000 x 1000."""
    import copy

    memo = {} if memo is None else memo
    out: list = []
    append, new_record, last_cols, cols_copy = out.append, tuple.__new__, None, None
    for r in records:
        if type(r) is PairRejection and _scalar_pair_record(r):
            cols = r[6]
            if type(cols) is tuple:
                append(r)
                continue
            if cols is not last_cols:
                last_cols, cols_copy = cols, copy.deepcopy(cols, memo)
            append(new_record(PairRejection, (r[0], r[1], r[2], r[3], r[4], r[5], cols_copy)))
        else:
            append(copy.deepcopy(r, memo))
    return out


def record_pair_rejection(mrmr_self: Any, pair: Any, gate: str, observed: Any, threshold: Any, reason: str, step: int, cols: Any) -> None:
    """:func:`record_fe_rejection` for a raw pair of the pair screen, without the string work: the row is a :class:`PairRejection`, expanded by :func:`ledger_rows` when the ledger is read.
    Capped exactly like ``record_fe_rejection`` (the cap marker and the later drops are its). While the pair screen has a sink open (``_fe_pair_rejection_sink``) the record goes there."""
    sink = getattr(mrmr_self, "_fe_pair_rejection_sink_", None)
    if sink is not None:
        sink.add(tuple.__new__(PairRejection, (pair, gate, observed, threshold, reason, step, cols)))
        return
    records = getattr(mrmr_self, "_fe_rejection_records_", None)
    if records is not None:
        _cap_cfg = getattr(mrmr_self, "fe_rejection_ledger_cap", None)
        _cap = int(FE_REJECTION_LEDGER_CAP if _cap_cfg is None else _cap_cfg)
        _len = len(records)
        if _len < _cap:
            records.append(tuple.__new__(PairRejection, (pair, gate, observed, threshold, reason, step, cols)))
            return
        if _len > _cap:
            return  # past the cap marker: nothing more is recorded
    record_fe_rejection(
        mrmr_self, gate=gate, candidate=str(pair), operands=pair, operator="pair", operand_names="(" + ", ".join(str(cols[i]) for i in pair) + ")",
        observed=observed, threshold=threshold, reason=reason, step=step,
    )


def ledger_rows(records: Any) -> list:
    """``records`` with every :class:`PairRejection` written out as its row (other records are rows already)."""
    return [r.as_row() if isinstance(r, PairRejection) else r for r in (records or ())]


_INT_TUPLE_TEXT = re.compile(r"\((-?\d+(?:, -?\d+)*),?\)")


def _wanted_int_tuples(wanted: "set[str]") -> "set[tuple] | None":
    """The tuples of integers whose ``str`` is a wanted text, or ``None`` when some wanted text could be the ``str`` of a plain tuple of other values.

    A text no plain tuple prints is skipped: a tuple of two or more items prints ", " between them, a 1-tuple ends in ",)", the empty one is "()"; ``(c__add__a)`` is none of them.
    """
    out = set()
    for w in wanted:
        if not w.startswith("(") or (", " not in w and not w.endswith(",)") and w != "()"):
            continue
        m = _INT_TUPLE_TEXT.fullmatch(w)
        if m is None:
            return None
        t = tuple(int(v) for v in m.group(1).split(", "))
        if repr(t) != w:  # the canonical text only ("(01, 2)" is not one)
            return None
        out.add(t)
    return out


def last_gate_by_candidate(records: Any, wanted: "set[str] | None" = None) -> "dict[str, str]":
    """``{candidate: last gate that rejected it}`` over ``records``; a :class:`PairRejection` contributes its candidate and gate without writing out the rest of its row.

    ``wanted``: the only candidates the caller will look up (the map then holds no others). A pair rejection's candidate is the text of a tuple of column positions (``"(12, 45)"``), so it is
    formatted only when a wanted name could be one: formatting every pair of a wide screen (hundreds of thousands) was a second of host time at the end of a 100000 x 1000 fit, for keys
    no output name matches."""
    last: "dict[str, str]" = {}
    pairs_wanted = wanted is None or any(w.startswith("(") for w in wanted)
    # a wanted text that is a printed tuple of integers is matched by the tuple first (a hash lookup), so a pair is formatted only when it can be one: the names of engineered columns
    # also start with "(" (``(c__add__a)``) and made every pair of the screen formatted; ``None`` when some wanted text could print a tuple of other values (every pair is formatted then)
    pair_tuples = _wanted_int_tuples(wanted) if wanted is not None and pairs_wanted else None
    if pair_tuples is not None and not pair_tuples:
        pairs_wanted = False  # no wanted text is a printed tuple: no pair can be one, so the pair records are passed over without the tuple lookup
    for r in records or ():
        if type(r) is PairRejection:
            if pairs_wanted and r[1]:
                if pair_tuples is not None and type(r[0]) is tuple:  # a plain tuple prints as one of the wanted integer tuples only when it equals it
                    try:
                        if r[0] not in pair_tuples:
                            continue
                    except TypeError:  # an unhashable item: formatted below
                        pass
                key = str(r[0])
                if wanted is None or key in wanted:
                    last[key] = str(r[1])
        elif isinstance(r, dict) and r.get("gate") and r.get("candidate") is not None:
            key = str(r["candidate"])
            if wanted is None or key in wanted:
                last[key] = str(r["gate"])
    return last


def _pair_ledger_frame_build(mrmr_self: Any, records: Any, columns: "list[str]") -> "pd.DataFrame | None":
    """:func:`_ledger_frame` for a ledger of :class:`PairRejection` rows (plus any plain row dicts, e.g. the cap marker) over plain non-negative integer positions and one shared column-name
    list, built from whole columns (one comprehension per column, each distinct text formatted from the integers directly) instead of one Python pass per record: the operand names are
    resolved here too, so the caller's :func:`_resolve_index_columns` pass is not needed. ``None`` when the records do not fit that shape (the per-record builder runs).
    """
    if not records:
        return None
    pr_idx = [i for i, r in enumerate(records) if type(r) is PairRejection]
    if not pr_idx:
        return None
    d_idx = [i for i, r in enumerate(records) if type(r) is not PairRejection]
    if any(type(records[i]) is not dict for i in d_idx):
        return None
    prs = [records[i] for i in pr_idx]
    pairs, gates, obs_v, thr_v, reasons, steps, cols_v = zip(*prs)  # one C pass transposes the records into field columns
    cols0 = cols_v[0]
    if cols_v.count(cols0) != len(cols_v):  # identity first, so the shared list costs a pointer compare each
        return None
    if set(map(type, pairs)) != {tuple} or set(map(len, pairs)) != {2}:
        return None
    try:
        ab = np.fromiter(itertools.chain.from_iterable(pairs), dtype=np.int64, count=2 * len(pairs)).reshape(-1, 2)  # a non-integer entry raises: the per-record builder runs
    except (TypeError, ValueError, OverflowError) as exc:
        logger.debug("pair ledger columnar build skipped (%s); per-record builder used", type(exc).__name__)
        return None
    if int(ab.min()) < 0 or any(type(v) is not int for v in pairs[0]):
        return None
    fni = getattr(mrmr_self, "feature_names_in_", None)
    have_names = fni is not None
    names = [str(n) for n in fni] if fni is not None else []
    if have_names and not names:
        return None
    raw_names = [str(c) for c in cols0] if not have_names else []
    if not have_names and int(ab.max()) >= len(raw_names):
        return None  # the per-record builder raises the same IndexError and the caller returns the empty frame
    # the strings below are built by whole-array concatenation of the per-index texts, not one f-string per record
    ia, ib = ab[:, 0], ab[:, 1]
    top = int(ab.max()) + 1
    idx_txt = np.asarray([str(i) for i in range(top)], dtype=object)
    texts = ["(%s, %s)" % ab_ for ab_ in zip(idx_txt[ia].tolist(), idx_txt[ib].tolist())]
    try:
        # Intentional float64: ledger statistics are reported as Python floats
        obs_a = np.asarray(obs_v, dtype=np.float64)
        # Intentional float64: ledger statistics are reported as Python floats
        thr_a = np.asarray(thr_v, dtype=np.float64)
    except (TypeError, ValueError):
        # Intentional float64: ledger statistics are reported as Python floats
        obs_a = np.asarray([_safe_float(v) for v in obs_v], dtype=np.float64)
        # Intentional float64: ledger statistics are reported as Python floats
        thr_a = np.asarray([_safe_float(v) for v in thr_v], dtype=np.float64)
    ok = np.isfinite(obs_a) & np.isfinite(thr_a)
    with np.errstate(invalid="ignore"):
        mrg = np.where(ok, obs_a - thr_a, np.nan).tolist()
    obs, thr = obs_a.tolist(), thr_a.tolist()
    if have_names:
        n_names = len(names)
        nm_txt = np.asarray([names[i] if i < n_names else f"<engineered#{i}>" for i in range(top)], dtype=object)
    else:
        nm_txt = np.asarray([raw_names[i] for i in range(top)], dtype=object)
    onames = ["(%s, %s)" % ab_ for ab_ in zip(nm_txt[ia].tolist(), nm_txt[ib].tolist())]
    fast: "dict[str, list]" = {
        "candidate": texts, "operands": texts, "operator": ["pair"] * len(prs), "gate": [str(g) for g in gates], "observed": obs, "threshold": thr, "margin": mrg,
        "reason": [str(g) for g in reasons], "step": [int(g) for g in steps], "operand_names": onames,
    }
    if not d_idx:
        return pd.DataFrame(fast, columns=columns)  # copy-ok: the columns are Python lists built just above, there is no shared buffer to copy
    rows = [records[i] for i in d_idx]
    render = _operand_renderer(names) if have_names else None
    merged: dict = {}
    for c in columns:
        col = np.empty(len(pr_idx) + len(d_idx), dtype=object)
        col[pr_idx] = np.asarray(fast[c], dtype=object) if len(fast[c]) else np.empty(0, dtype=object)
        if c == "operand_names" and render is not None:
            col[d_idx] = [render(r.get("operands")) for r in rows]
        else:
            col[d_idx] = [r.get(c) for r in rows]
        merged[c] = col.tolist()
    return pd.DataFrame(merged, columns=columns)  # copy-ok: the columns are Python lists built just above, there is no shared buffer to copy


def _pair_ledger_frame(mrmr_self: Any, records: Any, columns: "list[str]") -> "pd.DataFrame | None":
    """:func:`_pair_ledger_frame_build` with the cyclic collector paused: it builds half a million tuples and strings that hold no cycles, and the collections they trigger were a quarter of the time."""
    import gc

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _pair_ledger_frame_build(mrmr_self, records, columns)
    finally:
        if was_enabled:
            gc.enable()


def _ledger_frame(mrmr_self: Any, records: Any, columns: "list[str]") -> pd.DataFrame:
    """The ledger frame built column by column: a :class:`PairRejection` contributes its fields straight to the column lists (a row dict per record and a frame from a list of 500000 dicts took 8 s), the
    other records are the dicts they always were. A pair row's operand names come from the fit's working column names only when the estimator has no ``feature_names_in_`` to resolve them from afterwards
    (``_resolve_index_columns`` rewrites the column when it has)."""
    have_names = getattr(mrmr_self, "feature_names_in_", None) is not None
    out: dict = {c: [] for c in columns}
    cand, oper, optr, gate, obs, thr, mrg, reason, step, onames = (out[c] for c in ("candidate", "operands", "operator", "gate", "observed", "threshold", "margin", "reason", "step", "operand_names"))
    nan = float("nan")
    for r in records:
        if isinstance(r, PairRejection):
            o, t = _safe_float(r.observed), _safe_float(r.threshold)
            cand.append(str(r.pair))
            oper.append(_operands_str(r.pair))
            optr.append("pair")
            gate.append(str(r.gate))
            obs.append(o)
            thr.append(t)
            mrg.append(o - t if (o == o and t == t and abs(o) != float("inf") and abs(t) != float("inf")) else nan)
            reason.append(str(r.reason))
            step.append(int(r.step))
            onames.append("" if have_names else "(" + ", ".join(str(r.cols[i]) for i in r.pair) + ")")
        else:
            for c in columns:
                out[c].append(r.get(c))
    return pd.DataFrame(out, columns=columns)  # copy-ok: the columns are Python lists built just above, there is no shared buffer to copy


def compute_fe_rejection_ledger(mrmr_self: Any, records: Any = None) -> pd.DataFrame:
    """Build the ``fe_rejection_ledger_`` DataFrame from ``records`` (default: ``_fe_rejection_records_``).

    Pure-read; returns an empty (correctly-shaped) frame when there are no records.
    """
    columns = list(_LEDGER_COLUMNS)
    empty = pd.DataFrame({col: pd.Series([], dtype=object) for col in columns}, copy=False)
    if records is None:
        records = getattr(mrmr_self, "_fe_rejection_records_", None)
    if not records:
        return empty
    try:
        df = _pair_ledger_frame(mrmr_self, records, columns)
        if df is not None:
            return df
        df = _ledger_frame(mrmr_self, records, columns)
    except Exception as exc:
        logger.warning("MRMR fe_rejection_ledger_ build failed (%s); returning empty.", exc)
        return empty
    _resolve_index_columns(mrmr_self, df)
    return df


def _operand_renderer(names: "list[str]") -> "Callable[[Any], str]":
    """A function that renders the operands of one record as ``(name, name, ...)``: positions are named from ``names`` (a position past the raw columns is marked engineered), names are kept."""
    # the position -> name table keyed by the text of the position: the records store "(0, 1)" and a piece of it is looked up as it is, with no int() and no call (4.2 s for 500000 distinct tuples)
    by_text = {str(i): n for i, n in enumerate(names)}

    def _name(v: Any) -> str:
        """One operand: a raw name, an engineered marker, or the value unchanged if it is not a position."""
        if isinstance(v, str):
            return v
        try:
            i = int(v)
        except (TypeError, ValueError) as _exc:
            logger.debug("_name fell back to its default after %s", type(_exc).__name__)
            return str(v)
        return names[i] if 0 <= i < len(names) else f"<engineered#{i}>"

    def _piece(p: str) -> str:
        """One piece of a stored operand text: a position (named, or marked engineered when it is past the raw columns) or a name that is kept."""
        hit = by_text.get(p)
        return hit if hit is not None else _name(int(p) if p.isdigit() else p)

    def _row(ops: Any) -> str:
        """The whole operand tuple, rendered."""
        if ops is None:
            return ""
        if isinstance(ops, str) and ops.startswith("(") and ops.endswith(")"):
            # the records store ``_operands_str`` text, "(0, 1)"; resolve each piece
            pieces = [p for p in ops[1:-1].split(", ") if p]
            return "(" + ", ".join([_piece(p) for p in pieces]) + ")" if pieces else ""
        if isinstance(ops, np.ndarray):
            ops = ops.tolist()
        if isinstance(ops, (list, tuple)):
            return "(" + ", ".join(_name(o) for o in ops) + ")" if len(ops) else ""
        return _name(ops)

    return _row


def _render_distinct(operands: Any, row: "Callable[[Any], str]") -> "list[str]":
    """``row(o)`` for every ``o`` of ``operands``, each DISTINCT operand tuple rendered once (a pair is recorded once per operator and gate: 500000 records, 25000 to 500000 distinct tuples)."""
    rendered: dict = {}
    out: list = []
    for o in operands:
        try:
            text = rendered.get(o)
            if text is None:  # ``row`` always returns a string, so None means "not seen yet"
                text = rendered[o] = row(o)
        except TypeError:  # an unhashable operand (an array) is rendered where it is met; a NaN is a new key at every lookup, so it is too
            text = row(o)
        out.append(text)
    return out


def _resolve_index_columns(mrmr_self: Any, df: pd.DataFrame) -> None:
    """Add readable ``operand_names`` beside the raw positional ``operands``, in place.

    The pair-level gates record positions into the FE working matrix, not names, so a row reads ``(2, 3)`` and the reader has to reconstruct the column order to
    learn it means ``(c, d)``. Worse, a position at or beyond the raw column count is an ENGINEERED column appended to the pool, which is indistinguishable from a
    raw one by looking at the number. Both cost real debugging time, so resolve what can be resolved and leave the rest visibly marked rather than silently
    ambiguous.
    """
    try:
        # feature_names_in_ is an ndarray after fit; ``arr or []`` raised "truth value ... ambiguous".
        _fni = getattr(mrmr_self, "feature_names_in_", None)
        names = [] if _fni is None else [str(n) for n in _fni]
        if not names or "operands" not in df.columns:
            return
        resolved = _render_distinct(df["operands"], _operand_renderer(names))
        if any(resolved):
            df["operand_names"] = resolved
    except Exception as exc:  # nosec B110 - a readability aid must never break the ledger
        logger.debug("fe_rejection_ledger_: operand-name resolution failed: %s", exc)


def populate_fe_admission_ledger(mrmr_self: Any) -> None:
    """Stash ``fe_admission_ledger_`` (one row per candidate a gate admitted) on the estimator; never raises."""
    try:
        records = getattr(mrmr_self, "_fe_admission_records_", None) or []
        df = pd.DataFrame(list(records), columns=list(_ADMISSION_COLUMNS), copy=False) if records else pd.DataFrame({c: pd.Series([], dtype=object) for c in _ADMISSION_COLUMNS}, copy=False)
        _resolve_index_columns(mrmr_self, df)
        mrmr_self.fe_admission_ledger_ = df
    except Exception as exc:
        logger.warning("MRMR.fit: fe_admission_ledger_ population failed (%s: %s); it stays empty.", type(exc).__name__, exc)
        mrmr_self.fe_admission_ledger_ = pd.DataFrame({c: pd.Series([], dtype=object) for c in _ADMISSION_COLUMNS}, copy=False)


#: ``__dict__`` key of the records whose ledger frame is still to be built (see :func:`populate_fe_rejection_ledger` and :func:`pending_rejection_ledger`).
PENDING_LEDGER_KEY = "_fe_rejection_ledger_src_"


def pending_rejection_ledger(mrmr_self: Any) -> pd.DataFrame:
    """The ``fe_rejection_ledger_`` read of an estimator whose frame is still pending: built from the kept records once, stored in ``__dict__`` and returned. Raises ``AttributeError`` when there is
    neither a frame nor pending records (an unfitted estimator reads as one without the attribute, as before)."""
    d = mrmr_self.__dict__
    if "fe_rejection_ledger_" in d:
        return d["fe_rejection_ledger_"]
    if PENDING_LEDGER_KEY not in d:
        raise AttributeError("fe_rejection_ledger_")
    try:
        led = compute_fe_rejection_ledger(mrmr_self, d[PENDING_LEDGER_KEY])
    except Exception as exc:
        logger.warning("MRMR: fe_rejection_ledger_ build failed (%s: %s); it is empty.", type(exc).__name__, exc)
        led = pd.DataFrame({col: pd.Series([], dtype=object) for col in _LEDGER_COLUMNS}, copy=False)
    d["fe_rejection_ledger_"] = led
    d.pop(PENDING_LEDGER_KEY, None)
    return led


@fe_timed("stage:fe_rejection_ledger")
def populate_fe_rejection_ledger(mrmr_self: Any) -> None:
    """Run ``compute_fe_rejection_ledger`` and stash the result on the estimator.

    Mirrors ``populate_fe_provenance``: wrapped here so the parent module stays under its LOC budget and the fallback schema is centralised. Never raises.
    """
    try:
        if isinstance(getattr(type(mrmr_self), "fe_rejection_ledger_", None), property):
            # the estimator builds the frame when the attribute is first read (pending_rejection_ledger): formatting the half a million rows of a wide fit was 1.5 s at the end of every fit
            # with the card idle, for a frame most fits never read. The records list is kept by reference: the next fit starts a new list, so this one is not changed after the fit.
            d = mrmr_self.__dict__
            d.pop("fe_rejection_ledger_", None)
            records = getattr(mrmr_self, "_fe_rejection_records_", None)
            d[PENDING_LEDGER_KEY] = records if records is not None else []
        else:
            mrmr_self.fe_rejection_ledger_ = compute_fe_rejection_ledger(mrmr_self)  # resolves the operand names itself: a second pass over the 500000 records of a large fit was 4 s
        populate_fe_admission_ledger(mrmr_self)
    except Exception as exc:
        logger.warning(
            "MRMR.fit: fe_rejection_ledger_ population failed (%s: %s); " "get_fe_rejection_report() will surface the empty-DataFrame message.",
            type(exc).__name__,
            exc,
        )
        mrmr_self.fe_rejection_ledger_ = pd.DataFrame({col: pd.Series([], dtype=object) for col in _LEDGER_COLUMNS}, copy=False)


def get_fe_rejection_report(mrmr_self: Any) -> str:
    """Render ``fe_rejection_ledger_`` as a single human-readable string.

    Header summarises rejection counts per gate; body is the full DataFrame. Returns an explanatory message (never raises) when the ledger is empty / missing.
    """
    led = getattr(mrmr_self, "fe_rejection_ledger_", None)
    if led is None or not isinstance(led, pd.DataFrame) or led.empty:
        return (
            "MRMR.fe_rejection_ledger_ is empty: estimator is unfitted, no FE candidate was "
            "rejected this fit, or the fitted attributes have been wiped. Call fit() first."
        )
    by_gate = led.groupby("gate", dropna=False).size().sort_values(ascending=False)
    header_parts = [f"{gate}={count}" for gate, count in by_gate.items()]
    header = "MRMR FE rejection ledger: " + ", ".join(header_parts)
    table = led.to_string(index=False)
    return str(header + "\n" + table)


def _drain_fe_rejection_records(mrmr_self: Any, records: list, step: int) -> None:
    """Append caller-collected rejection dicts to the MRMR ledger, one ``record_fe_rejection`` call each."""
    for rec in records:
        record_fe_rejection(mrmr_self, step=int(step), **rec)
