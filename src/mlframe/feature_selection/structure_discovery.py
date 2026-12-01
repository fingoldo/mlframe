"""Standalone structure-discovery / EDA tool: ``discover_structure(X, y) -> StructureReport``.

Surfaces the hidden DISCRETE structural relationships the four FE detectors find - turning them from silent feature-emitters into a
user-facing insight tool. A correlation matrix or a tree-importance plot never reveals that ``y`` depends on ``gcd(price, quantity)``,
on ``(a + b) mod 7``, on a regime switch ``c > tau ? a : b``, or on ``argmax(a, b, c)``; these relationships are number-theoretic /
non-smooth / comparison-based, so smooth bases and a single correlation coefficient cannot express them. This runs the four shipped
detectors on ``(X, y)`` and returns a ranked, human-readable report of what it found.

It REUSES the detectors verbatim - it does NOT reimplement detection, the MI scoring, the permutation-null gate, or the
best-existing-op baseline. Each detector already returns only ``responded`` hits (cleared both the smooth-basis / best-existing-op
baseline AND a permutation-null upper band), so the 0-false-discovery guarantee on structureless data is INHERITED: a smooth / linear /
noise frame returns an EMPTY report.

Usage
-----
>>> import numpy as np, pandas as pd
>>> from mlframe.feature_selection import discover_structure
>>> rng = np.random.default_rng(0)
>>> a = rng.integers(1, 40, 2000); b = rng.integers(1, 40, 2000)
>>> X = pd.DataFrame({"price": a, "quantity": b, "noise": rng.normal(size=2000)})
>>> y = np.gcd(a, b)                      # y is literally gcd(price, quantity)
>>> report = discover_structure(X, y)
>>> print(report)                         # ranked human-readable block
StructureReport: ... discovered relationship(s) over 3 columns ...
   1. y depends on gcd(price, quantity) ...
>>> report.relations[0].kind, report.relations[0].columns
('gcd', ('price', 'quantity'))

Cheap: it is the same bounded cheap-first scans the operators run inside MRMR (budget-guarded by ``max_int_cols`` / the operator
internal caps), with no full MRMR fit. On n=2000, p<=20 it runs in ~1-2s.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from mlframe.utils.log_throttle import log_throttle
logger = logging.getLogger(__name__)

__all__ = [
    "DiscoveredRelation",
    "StructureReport",
    "discover_structure",
    "structure_report_from_recipes",
]

# The families this tool can surface. ``include`` accepts the coarse family names; each maps to one or more fine ``kind`` labels.
_FAMILIES = ("modular", "lattice", "argmax", "gate")


@dataclass(frozen=True)
class DiscoveredRelation:
    """One discovered structural relationship between source columns of X and the target y.

    Attributes
    ----------
    kind
        Fine relationship label: one of ``gcd`` / ``lcm`` / ``bitwise_and`` / ``modular`` / ``parity`` / ``period`` / ``argmax`` /
        ``gate_select`` / ``gate_mask``. (``modular`` covers ``(a+b) mod m`` style residues; ``parity`` is ``mod 2``; ``period`` is a
        single-column hidden integer period.)
    columns
        The SOURCE column NAMES (not indices) the relationship is over, in operand order.
    parameter
        The detected structural parameter: the modulus ``m`` for modular kinds, the threshold ``tau`` for gate kinds, ``None`` otherwise.
    mi
        Engineered-column plug-in MI vs y (nats) - how strongly the discovered structure explains y.
    baseline_mi
        MI of the best EXISTING op / raw operand the relationship is gated against - the floor the structure had to beat.
    lift
        ``mi / baseline_mi`` (clamped; ``inf`` when the baseline is ~0). How much the discovered structure adds over what a selector
        already had from the raw columns / cheap ops.
    description
        One-line human-readable summary, e.g. ``"y depends on gcd(price, quantity)  [MI 0.47, lift 6.9x, p<0.01]"``.
    p_value
        Permutation-test significance of the discovered structure: the fraction of ``significance_n_perm`` permuted-y nulls whose
        engineered-column MI matched or exceeded the observed MI, ``(1 + #ge) / (1 + n_perm)``. ``nan`` when significance testing is
        off (``significance_n_perm=0``) or unavailable (the fitted-MRMR accessor, which has no y). The detectors' own 12-perm gate
        already filtered false discovery; this is a deeper, reportable p-value for the EDA surface where the user wants a confidence.
        Only the modular family re-runs its modulus search under each permutation; for lattice / argmax / gate hits the null is conditional on the
        already-selected columns (and threshold ``tau``), so it does not account for the search that chose them and is anti-conservative as a
        family-wise p-value.
    """

    kind: str
    columns: tuple[str, ...]
    parameter: Optional[float]
    mi: float
    baseline_mi: float
    lift: float
    description: str
    p_value: float = float("nan")


@dataclass
class StructureReport:
    """Ranked report of the discrete structural relationships ``discover_structure`` found in ``(X, y)``.

    ``relations`` is ranked by MI descending (then lift), capped at ``top_k``. Empty when nothing responded - the headline
    anti-false-discovery guarantee on smooth / linear / noise frames. ``str(report)`` / ``report.summary()`` render a readable block;
    ``skipped`` carries a reason string when the scan was skipped (e.g. 2D y)."""

    relations: list[DiscoveredRelation] = field(default_factory=list)
    n_columns: int = 0
    n_integer_columns: int = 0
    skipped: Optional[str] = None

    def __bool__(self) -> bool:
        return bool(self.relations)

    def __len__(self) -> int:
        return len(self.relations)

    def __iter__(self):
        return iter(self.relations)

    def summary(self) -> str:
        """Human-readable ranked block."""
        header = (
            f"StructureReport: {len(self.relations)} discovered relationship(s) " f"over {self.n_columns} columns ({self.n_integer_columns} integer-eligible)."
        )
        if self.skipped and not self.relations:
            return f"{header}\n  (scan skipped: {self.skipped})"
        if not self.relations:
            return f"{header}\n  no discrete structural relationships detected."
        lines = [header]
        for i, r in enumerate(self.relations, 1):
            lines.append(f"  {i:>2}. {r.description}")
        if self.skipped:
            # a scan that only partly failed still reports what the healthy detector families found, then says what was skipped
            lines.append(f"  (scan incomplete: {self.skipped})")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _lift(mi: float, baseline_mi: float) -> float:
    """``mi / baseline_mi`` clamped to a finite-ish lift; ``inf`` when the baseline is ~0 (the structure is the ENTIRE signal)."""
    if baseline_mi <= 1e-9:
        return float("inf")
    return float(mi / baseline_mi)


def _fmt_lift(lift: float) -> str:
    """Human-readable lift suffix, e.g. ``6.9x``; ``inf`` when the baseline was ~0 (structure is the entire signal)."""
    return "inf" if not np.isfinite(lift) else f"{lift:.1f}x"


def _column_perm_pvalue(feat_col, yb, nbins: int, n_perm: int, seed: int) -> float:
    """Deeper permutation p-value for one engineered column vs the (already-binned) target. ``(1 + #{perm_mi >= obs}) / (1 + n_perm)``.

    The detectors gate on a cheap 12-perm null (enough for a yes/no decision); this offline EDA pass affords a larger ``n_perm`` so the
    reported p-value resolves below ~0.01. Returns ``nan`` when disabled (``n_perm<=0``) or the column is degenerate."""
    if int(n_perm) <= 0:
        return float("nan")
    from mlframe.feature_selection.filters.shared import mi as _mi
    from mlframe.feature_selection.filters.shared import crit_np_dtype as _crit_np_dtype
    col = np.ascontiguousarray(np.asarray(feat_col, dtype=_crit_np_dtype()))
    yb = np.asarray(yb)
    obs = _mi(col, yb, nbins=nbins)
    if not np.isfinite(obs):
        return float("nan")
    rng = np.random.default_rng(int(seed))
    ge = sum(1 for _ in range(int(n_perm)) if _mi(col, rng.permutation(yb), nbins=nbins) >= obs)
    # Through the canonical helper so `MLFRAME_MRMR_ADDONE_PVALUE` reaches this site too. This function
    # also SHADOWS the canonical `_perm_pvalue` name with a different signature, which is why the drift was
    # easy to miss on a grep.
    from mlframe.feature_selection.filters.shared import perm_pvalue as _canonical_perm_pvalue

    return _canonical_perm_pvalue(ge, int(n_perm))


def _modulus_search_pvalue(X, y, hit, best_mi: float, nbins: int, n_perm: int, seed: int) -> float:
    """Permutation p-value of a modular hit that accounts for the modulus search: each permuted y re-runs :func:`escalate_modulus` and the null is the best MI over
    the searched moduli, so a fine modulus picked out of ~15 candidates is not credited as if it were the only one tried. ``nan`` when disabled."""
    if int(n_perm) <= 0 or not np.isfinite(best_mi):
        return float("nan")
    from mlframe.feature_selection.filters.shared import escalate_modulus, perm_pvalue as _canonical_perm_pvalue

    rng = np.random.default_rng(int(seed))
    y_arr = np.asarray(y)
    from mlframe.feature_selection.filters.shared import host_residue_path

    if not host_residue_path():
        ge = sum(1 for _ in range(int(n_perm)) if escalate_modulus(X, rng.permutation(y_arr), hit, nbins=nbins)[1] >= best_mi)
        return _canonical_perm_pvalue(ge, int(n_perm))
    from mlframe.feature_selection.filters.shared import perm_best_mis
    from mlframe.feature_selection.filters.shared import encode_y_for_classif_mi

    # Permutations are drawn in the same sequence as the per-permutation loop and scored in blocks, so memory stays at
    # about 64 MB of encoded targets however large n is.
    block = max(1, min(int(n_perm), (64 << 20) // (8 * max(1, y_arr.shape[0]))))
    ge = 0
    for start in range(0, int(n_perm), block):
        stop = min(int(n_perm), start + block)
        yi_block = np.stack([encode_y_for_classif_mi(rng.permutation(y_arr)) for _ in range(stop - start)])
        ge += int(np.sum(perm_best_mis(hit, X, yi_block, nbins) >= best_mi))
    return _canonical_perm_pvalue(ge, int(n_perm))


def _fmt_p(p: float, n_perm: int) -> str:
    """``p<lo`` at the permutation-resolution floor, else ``p=value``; empty string when significance is off (nan)."""
    if not np.isfinite(p):
        return ""
    lo = 1.0 / (1.0 + int(n_perm))
    return f", p<{lo:.3f}" if p <= lo + 1e-12 else f", p={p:.3f}"


def _modular_kind(op: str, modulus: int) -> str:
    """Fine kind label for a modular hit: ``parity`` (mod 2), ``period`` (single-column self op), else ``modular``."""
    if int(modulus) == 2:
        return "parity"
    if op == "self":
        return "period"
    return "modular"


def _modular_op_text(op: str, cols: tuple) -> str:
    """The operand expression for a modular op, written with its symbol: ``a - b`` for diff, not ``a diff b`` (audit 25-F22).

    Shared by the live detector and the recipe report, so a fit that found ``a - b mod 7`` reads the same from either path.
    """
    if op == "self":
        return str(cols[0])
    symbols = {"sum": " + ", "sum3": " + ", "diff": " - ", "prod": " * "}
    if op in symbols:
        return symbols[op].join(cols)
    return " ? ".join(cols)


def _modular_relations(X, y, names_ok, nbins, seed, max_int_cols, n_perm):
    """Run the cheap modular scan (``(a+b) mod m`` / parity / hidden period) over the integer-eligible columns and
    turn every ``responded`` hit into a :class:`DiscoveredRelation`, escalating to the best modulus found and
    attaching a deeper permutation p-value. Returns ``[]`` when the integer-column budget (``max_int_cols``) is
    exceeded or there are no integer columns."""
    from mlframe.feature_selection.filters import eligible_integer_columns
    from mlframe.feature_selection.filters.shared import cheap_modular_scan, escalate_modulus

    int_cols = eligible_integer_columns(X, names_ok)
    if len(int_cols) > int(max_int_cols) or len(int_cols) < 1:
        return []
    out = []
    for h in cheap_modular_scan(X, y, int_cols, nbins=nbins, seed=seed):
        if not h.responded:
            continue
        best_m, best_mi, _ = escalate_modulus(X, y, h, nbins=nbins)
        kind = _modular_kind(h.op, best_m)
        lift = _lift(best_mi, h.baseline_mi)
        cols = tuple(str(c) for c in h.cols)
        pval = _modulus_search_pvalue(X, y, h, best_mi, nbins, n_perm, seed)
        opdesc = _modular_op_text(h.op, cols)
        desc = f"y depends on ({opdesc}) mod {best_m}  [{kind}, MI {best_mi:.3f}, lift {_fmt_lift(lift)}{_fmt_p(pval, n_perm)}]"
        out.append(DiscoveredRelation(kind, cols, float(best_m), float(best_mi), float(h.baseline_mi), lift, desc, pval))
    return out


def _lattice_relations(X, y, names_ok, nbins, seed, max_int_cols, n_perm):
    """Run the cheap integer-lattice scan (``gcd`` / ``lcm`` / ``bitwise_and`` over column pairs) and turn every
    ``responded`` hit into a :class:`DiscoveredRelation`. Returns ``[]`` when the integer-column budget is exceeded
    or fewer than 2 integer-eligible columns are present (lattice ops need a pair)."""
    from mlframe.feature_selection.filters.shared import cheap_integer_lattice_scan, apply_integer_lattice
    from mlframe.feature_selection.filters import eligible_integer_columns

    int_cols = eligible_integer_columns(X, names_ok)
    if len(int_cols) > int(max_int_cols) or len(int_cols) < 2:
        return []
    out = []
    for h in cheap_integer_lattice_scan(X, y, int_cols, nbins=nbins, seed=seed):
        if not h.responded:
            continue
        lift = _lift(h.feat_mi, h.operand_floor)
        cols = tuple(str(c) for c in h.cols)
        pval = _column_perm_pvalue(apply_integer_lattice(X, h.op, h.cols), y, nbins, n_perm, seed)
        desc = f"y depends on {h.op}({', '.join(cols)})  [MI {h.feat_mi:.3f}, lift {_fmt_lift(lift)}{_fmt_p(pval, n_perm)}]"
        out.append(DiscoveredRelation(h.op, cols, None, float(h.feat_mi), float(h.operand_floor), lift, desc, pval))
    return out


def _argmax_relations(X, y, names_ok, nbins, seed, n_perm):
    """Run the cheap row-argmax scan (which of several columns is largest per row) and turn every ``responded``
    hit into a :class:`DiscoveredRelation`. Carries its own internal relevance-pruned budget (no ``max_int_cols``
    guard needed here, unlike the modular/lattice scans)."""
    from mlframe.feature_selection.filters.shared import cheap_row_argmax_scan, apply_row_argmax

    out = []
    for h in cheap_row_argmax_scan(X, y, names_ok, nbins=nbins, seed=seed):
        if not h.responded:
            continue
        lift = _lift(h.feat_mi, h.operand_floor)
        cols = tuple(str(c) for c in h.cols)
        pval = _column_perm_pvalue(apply_row_argmax(X, h.cols), y, nbins, n_perm, seed)
        desc = f"y depends on which of ({', '.join(cols)}) is largest (argmax)  " f"[MI {h.feat_mi:.3f}, lift {_fmt_lift(lift)}{_fmt_p(pval, n_perm)}]"
        out.append(DiscoveredRelation("argmax", cols, None, float(h.feat_mi), float(h.operand_floor), lift, desc, pval))
    return out


def _gate_relations(X, y, names_ok, nbins, seed, n_perm):
    """Run the cheap conditional-gate scan (regime switch ``c>tau ? a : b`` / masked interaction ``1[c>tau]*a``) and
    turn every ``responded`` hit into a :class:`DiscoveredRelation`, labelling it ``gate_select`` or ``gate_mask``
    per the detector's reported mode."""
    from mlframe.feature_selection.filters.shared import cheap_conditional_gate_scan, apply_conditional_gate

    out = []
    for h in cheap_conditional_gate_scan(X, y, names_ok, nbins=nbins, seed=seed):
        if not h.responded:
            continue
        lift = _lift(h.feat_mi, h.baseline_mi)
        cols = tuple(str(c) for c in h.cols)
        pval = _column_perm_pvalue(apply_conditional_gate(X, h.mode, h.cols, h.tau), y, nbins, n_perm, seed)
        if h.mode == "select":
            a, b, c = cols
            kind = "gate_select"
            desc = f"regime switch: y ~ ({a} if {c}>{h.tau:.3g} else {b})  " f"[MI {h.feat_mi:.3f}, lift {_fmt_lift(lift)}{_fmt_p(pval, n_perm)}]"
        else:
            a, c = cols
            kind = "gate_mask"
            desc = f"masked interaction: y ~ {a} * 1[{c}>{h.tau:.3g}]  " f"[MI {h.feat_mi:.3f}, lift {_fmt_lift(lift)}{_fmt_p(pval, n_perm)}]"
        out.append(DiscoveredRelation(kind, cols, float(h.tau), float(h.feat_mi), float(h.baseline_mi), lift, desc, pval))
    return out


def discover_structure(
    X: pd.DataFrame | np.ndarray,
    y: Any,
    *,
    nbins: int = 12,
    max_int_cols: int = 30,
    top_k: int = 20,
    include: Sequence[str] = _FAMILIES,
    seed: int = 0,
    significance_n_perm: int = 100,
) -> StructureReport:
    """Discover hidden DISCRETE structural relationships between the columns of ``X`` and the target ``y``.

    Runs the four shipped FE detectors - pairwise/n-way MODULAR (``(a+b) mod m`` / parity / hidden period), integer-LATTICE
    (``gcd`` / ``lcm`` / ``bitwise_and``), row-ARGMAX (which of a, b, c is largest), and conditional-GATE (regime switch
    ``c>tau ? a : b`` / masked interaction ``1[c>tau]*a``) - and returns a ranked, human-readable :class:`StructureReport` of what
    responded. Each detector's own permutation-null + best-existing-op gate is reused unchanged, so a smooth / linear / noise frame
    yields an EMPTY report (0 false discovery, inherited).

    Parameters
    ----------
    X : pandas.DataFrame (or numpy ndarray)
        Feature frame. An ndarray is wrapped with positional string names ``f0, f1, ...``.
    y : 1D array-like
        Target (classification or regression). A continuous y is quantile-binned internally (via the operators' shared
        ``bin_y_for_class_mi``) before MI scoring. A 2D y (multilabel / multi-target) is SKIPPED with a warning (mirrors the operators).
    nbins : int, default 12
        Binning resolution for the plug-in MI relevance scoring.
    max_int_cols : int, default 30
        Budget guard: the modular / lattice sweeps are skipped when the integer-eligible column count exceeds this (the wide-frame cost
        guard the operators use). Argmax / gate carry their own internal relevance-pruned budgets.
    top_k : int, default 20
        Cap on the number of returned relations (ranked by MI descending, then lift).
    include : sequence of str, default ("modular", "lattice", "argmax", "gate")
        Which detector families to run.
    seed : int, default 0
        Permutation-null seed (passed to each detector and to the significance test).
    significance_n_perm : int, default 100
        Permutations for the reportable p-value attached to each discovered relation (``DiscoveredRelation.p_value``). The detectors'
        own 12-perm gate already filtered false discovery; this deeper offline null resolves a confidence below ~0.01 for the EDA
        surface. Set to 0 to skip significance testing (faster; ``p_value`` is then ``nan`` and the p is omitted from the description).

    Returns
    -------
    StructureReport
        Ranked list of :class:`DiscoveredRelation`; empty when nothing responds.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> a = rng.integers(1, 40, 2000); b = rng.integers(1, 40, 2000)
    >>> X = pd.DataFrame({"price": a, "quantity": b, "noise": rng.normal(size=2000)})
    >>> report = discover_structure(X, np.gcd(a, b))
    >>> print(report)
    StructureReport: ... relationship(s) over 3 columns ...
       1. y depends on gcd(price, quantity) ...
    >>> rel = report.relations[0]
    >>> rel.kind, rel.columns, bool(rel.mi > 0.5)
    ('gcd', ('price', 'quantity'), True)
    """
    from mlframe.feature_selection.filters.shared import class_mi_fe_applicable, bin_y_for_class_mi

    import pandas as pd

    if not isinstance(X, pd.DataFrame):
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"discover_structure: X must be 2D; got shape {X_arr.shape}")
        X = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(X_arr.shape[1])])

    n_columns = X.shape[1]
    y_arr = np.asarray(y)
    if not class_mi_fe_applicable(y_arr):
        warnings.warn(
            "discover_structure: 2D / multi-target y is unsupported by the discrete structure detectors; "
            "returning an empty report. Pass a 1D classification or regression target.",
            stacklevel=2,
        )
        return StructureReport(relations=[], n_columns=n_columns, n_integer_columns=0, skipped="2D / multi-target y")

    yb = bin_y_for_class_mi(y_arr.ravel(), nbins=nbins)
    names = [str(c) for c in X.columns]

    from mlframe.feature_selection.filters import eligible_integer_columns

    n_int = len(eligible_integer_columns(X))

    include = tuple(include)
    n_perm = int(significance_n_perm)
    relations: list[DiscoveredRelation] = []
    families = (
        ("modular", lambda: _modular_relations(X, yb, names, nbins, seed, max_int_cols, n_perm)),
        ("lattice", lambda: _lattice_relations(X, yb, names, nbins, seed, max_int_cols, n_perm)),
        ("argmax", lambda: _argmax_relations(X, yb, names, nbins, seed, n_perm)),
        ("gate", lambda: _gate_relations(X, yb, names, nbins, seed, n_perm)),
    )
    # Each family runs under its own guard, so one failing detector does not skip the others, and a failed family is named in the
    # report rather than making an empty result look like "nothing found" (audit 25-F21).
    failed: list[str] = []
    for family, build in families:
        if family not in include:
            continue
        try:
            relations += build()
        except Exception as exc:  # best-effort: a detector failure must not break the EDA call
            failed.append(family)
            log_throttle(logger, "structure_discovery.detector_raised", logging.WARNING, "discover_structure: %s detector raised (%s); the other families still run", family, exc)

    relations.sort(key=lambda r: (r.mi, r.lift if np.isfinite(r.lift) else 1e18), reverse=True)
    return StructureReport(
        relations=relations[: int(top_k)],
        n_columns=n_columns,
        n_integer_columns=int(n_int),
        skipped=("failed detector famil" + ("y" if len(failed) == 1 else "ies") + ": " + ", ".join(failed)) if failed else None,
    )


def structure_report_from_recipes(recipes: Sequence[Any], *, n_columns: int = 0) -> StructureReport:
    """Assemble a :class:`StructureReport` from the frozen ``EngineeredRecipe`` objects a fitted MRMR already emitted.

    Reads ONLY the metadata the four detectors froze at fit time (``kind`` / ``src_names`` / ``extra`` op / modulus / tau / mode) - no
    re-scan, no y, near-free. Used by ``MRMR.discovered_structure_`` so a user who already fit MRMR can read what discrete structure was
    found. MI / baseline / lift are not available from the recipe (the fit did not freeze the scan's MI), so they are reported as ``nan``;
    the kind + columns + parameter (the structural facts) are exact."""
    relations: list[DiscoveredRelation] = []
    for r in recipes:
        kind = getattr(r, "kind", None)
        cols = tuple(str(c) for c in getattr(r, "src_names", ()))
        extra = getattr(r, "extra", {}) or {}
        if kind == "pairwise_modular":
            op, m = str(extra.get("op", "")), int(extra.get("modulus", 0) or 0)
            fine = _modular_kind(op, m) if m else "modular"
            opdesc = _modular_op_text(op, cols)
            desc = f"y depends on ({opdesc}) mod {m}  [{fine}]"
            relations.append(DiscoveredRelation(fine, cols, float(m), float("nan"), float("nan"), float("nan"), desc))
        elif kind == "pairwise_integer_lattice":
            op = str(extra.get("op", ""))
            desc = f"y depends on {op}({', '.join(cols)})"
            relations.append(DiscoveredRelation(op, cols, None, float("nan"), float("nan"), float("nan"), desc))
        elif kind == "row_argmax":
            desc = f"y depends on which of ({', '.join(cols)}) is largest (argmax)"
            relations.append(DiscoveredRelation("argmax", cols, None, float("nan"), float("nan"), float("nan"), desc))
        elif kind == "conditional_gate":
            mode, tau = str(extra.get("mode", "")), float(extra.get("tau", float("nan")))
            if mode == "select" and len(cols) == 3:
                a, b, c = cols
                desc = f"regime switch: y ~ ({a} if {c}>{tau:.3g} else {b})"
                relations.append(DiscoveredRelation("gate_select", cols, tau, float("nan"), float("nan"), float("nan"), desc))
            elif mode == "mask" and len(cols) == 2:
                a, c = cols
                desc = f"masked interaction: y ~ {a} * 1[{c}>{tau:.3g}]"
                relations.append(DiscoveredRelation("gate_mask", cols, tau, float("nan"), float("nan"), float("nan"), desc))
    return StructureReport(relations=relations, n_columns=int(n_columns), n_integer_columns=0)
