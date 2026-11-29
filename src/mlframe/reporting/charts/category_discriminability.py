"""Per-category-level discriminability screen for a binary target (Weight-of-Evidence magnitude).

Derived from Dyakonov's PZAD ``case_sdsj`` "gender coefficient" idea (rank category levels by ``|m - f| / (m + f)``, how
strongly a level tilts one class vs the other) and generalized to a proper supervised screen: for each level ``L`` of each
categorical feature, ``p = P(y=1 | level==L)`` against the overall ``base = P(y=1)``, and the discriminability is the
Weight-of-Evidence magnitude ``|WoE| = |ln( (p/(1-p)) / (base/(1-base)) )|`` with Laplace smoothing. Levels below a minimum
support floor are dropped (and the drop COUNT is logged, never silently), so a rare level's noisy rate cannot top the ranking.
The headline output is a horizontal bar of the top ``feature=level`` cells by ``|WoE|``, signed so a reader sees which levels
push toward the positive class (WoE > 0) vs the negative class (WoE < 0), with a reference line at WoE = 0.

RAM: never copies the frame. Only the individual categorical column views are pulled (as integer codes), one at a time; on a
huge frame the count pass runs on a bounded seeded row subsample (``_COUNT_SUBSAMPLE_CAP``) since a bincount over codes is cheap
and 200k rows already pin every level's rate tightly.

cProfile verdict (see ``_benchmarks/profile_category_discriminability.py``): the hot kernel is ``level_woe``'s per-row count
pass; the njit ``_level_counts_njit`` beats the two-``np.bincount`` numpy fallback 5.87x at n=100k (0.123 vs 0.721 ms) and
8.46x at n=1M (1.42 vs 12.04 ms) at 50 levels, so it is the default (numpy fallback kept for the no-numba env). The WoE itself
is a vectorized O(n_levels) close. Full-table cProfile at n=1M (subsampled to the 200k count cap) is ~43 ms end to end, split
across the count pass, the raw-rate bincount, and the top_k sort; no other actionable hotspot -- the per-feature
``astype("category")`` codes build is pandas C and is bounded by the high-cardinality skip (>1000 levels) + column-at-a-time
iteration.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from mlframe.reporting.charts._coerce_shared import UNHASHABLE_PROBE_ROWS, holds_non_scalar_elements
from mlframe.reporting.spec import AnnotationPanelSpec, BarPanelSpec, FigureSpec, PanelSpec

logger = logging.getLogger(__name__)

# A bincount over codes is cheap and 200k rows pin every level's rate tightly, so cap the count pass here on huge frames.
_COUNT_SUBSAMPLE_CAP: int = 200_000
# Columns with more levels than this are treated as identifiers / free text, not categoricals worth a per-level screen.
_MAX_CARDINALITY: int = 1000
# Positive-class color (WoE > 0, level tilts toward y=1) vs negative-class color (WoE < 0), used to sign the bars.
_POS_COLOR: str = "#2ca02c"
_NEG_COLOR: str = "#d62728"


def _numpy_level_counts(codes: np.ndarray, y: np.ndarray, n_levels: int):
    """numpy fallback (bit-identical accumulation to the njit path) when numba is unavailable: per-category-level positive-count + total-count via two ``np.bincount`` calls."""
    keep = codes >= 0
    kc = codes[keep]
    tot = np.bincount(kc, minlength=n_levels).astype(np.float64)
    pos = np.bincount(kc, weights=y[keep], minlength=n_levels)
    return pos, tot


try:
    import numba

    @numba.njit(cache=True)
    def _level_counts_njit(codes: np.ndarray, y: np.ndarray, n_levels: int):
        """njit fast path: per-category-level positive-count + total-count in one pass over ``codes``, skipping missing (code < 0) rows."""
        # One row pass accumulating positive-count + total-count per level; codes < 0 (missing / NaN category) are skipped.
        pos = np.zeros(n_levels, dtype=np.float64)
        tot = np.zeros(n_levels, dtype=np.float64)
        for i in range(codes.shape[0]):
            c = codes[i]
            if c < 0:
                continue
            pos[c] += y[i]
            tot[c] += 1.0
        return pos, tot

    _HAS_NUMBA = True
except ImportError:  # numba unavailable: two-bincount numpy fallback (bit-identical accumulation, just slower).
    _HAS_NUMBA = False

    _level_counts_njit = _numpy_level_counts


# Rows probed when deciding whether an object column holds non-scalar (unhashable) elements. The probe is a
# Python-level scan, so it must not be O(n): see the call site for the measured cost of scanning the whole column.
_UNHASHABLE_PROBE_ROWS: int = UNHASHABLE_PROBE_ROWS


def level_woe(
    level_codes: np.ndarray,
    y: np.ndarray,
    n_levels: int,
    base_rate: float,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weight-of-Evidence magnitude driver: return ``(woe, count, positives)`` per level of one categorical feature.

    ``woe[L] = ln( (p_L/(1-p_L)) / (base/(1-base)) )`` with Laplace-smoothed ``p_L = (pos_L + alpha) / (tot_L + 2*alpha)``; the
    sign is kept (positive => level tilts toward ``y=1``). ``count`` is the raw per-level total. The per-row count pass is the
    hot kernel (njit; numpy-bincount fallback). Missing-category codes (< 0, e.g. pandas ``cat.codes`` of NaN) are skipped.
    """
    codes = np.ascontiguousarray(level_codes, dtype=np.int64)
    yf = np.ascontiguousarray(y, dtype=np.float64)
    nl = int(n_levels)
    if nl <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    pos, tot = _level_counts_njit(codes, yf, nl)
    p = (pos + alpha) / (tot + 2.0 * alpha)
    base = min(max(float(base_rate), 1e-12), 1.0 - 1e-12)
    base_logit = np.log(base / (1.0 - base))
    woe = np.log(p / (1.0 - p)) - base_logit
    # ``pos`` rides along because this kernel already has it: the caller used to recompute the same per-level
    # positive counts with two length-n gathers and a second bincount over the identical data.
    return woe, tot, pos


def _iter_categorical_columns(X: Any, features: Optional[Sequence[str]]):
    """Yield ``(feature_name, codes, labels)`` for each categorical column: caller-provided ``features`` or auto-detected.

    Codes are the integer category codes (missing => -1); labels are the level names. High-cardinality (> ``_MAX_CARDINALITY``)
    and non-categorical columns are skipped so an identifier / continuous column never enters the per-level screen.
    """
    import pandas as pd

    def _is_categorical_like(col) -> bool:
        """True if ``col`` should be treated as categorical: pandas CategoricalDtype, or a non-list/array-holding object column."""
        dt = col.dtype
        if isinstance(dt, pd.CategoricalDtype):
            return True
        if pd.api.types.is_object_dtype(dt):
            # An object column holding non-scalar elements (e.g. a materialized embedding column) can't be
            # categorized -- ``s.astype("category")`` factorizes via hashing, and numpy arrays/lists aren't
            # hashable, raising "TypeError: unhashable type: 'numpy.ndarray'". A single embedding vector isn't
            # a meaningful category anyway, so treat such a column as non-categorical here.
            return not holds_non_scalar_elements(col)  # probes the first _UNHASHABLE_PROBE_ROWS non-null rows (20-F22)
        # pandas' dedicated string dtype (StringDtype, and the newer numpy-backed "str" dtype some
        # pandas versions/configs infer by default for plain-string columns instead of object) can
        # only ever hold actual strings/NA -- no embedding-column hashability concern, unlike object.
        if pd.api.types.is_string_dtype(dt):
            return True
        # polars Series carry no pandas dtype object; string-ify the dtype instead of importing polars (X may be
        # pandas-only in most callers -- an unconditional polars import here would be a needless hard dependency).
        return str(dt) in ("Utf8", "String", "Categorical", "Enum", "Object")

    if features is not None:
        # Caller-supplied ``features`` (e.g. the suite's full ranked feature_names list) is NOT pre-filtered to
        # categorical-only -- apply the same _is_categorical_like check as the auto-detect branch so a numeric or
        # embedding column in the list doesn't reach the unconditional astype("category") below (an embedding
        # column's list/array elements aren't hashable and would crash the categorize).
        cols = [c for c in features if c in X.columns and _is_categorical_like(X[c])]
    else:
        cols = [c for c in X.columns if _is_categorical_like(X[c])]
    for col in cols:
        s = X[col]
        # A polars column has no ``.astype``/``.cat`` accessor -- pull it to a pandas Series (narrow, single-column,
        # never a whole-frame copy) before the pandas-only categorical-codes machinery below.
        if hasattr(s, "to_pandas"):
            s = s.to_pandas()
        cat = s if isinstance(s.dtype, pd.CategoricalDtype) else s.astype("category")
        labels = list(cat.cat.categories)
        if len(labels) < 1 or len(labels) > _MAX_CARDINALITY:
            if len(labels) > _MAX_CARDINALITY:
                logger.info(
                    "category_discriminability: skipped high-cardinality column %r (%d levels in the %d sampled rows; "
                    "the full-column count reported elsewhere is larger)",
                    col, len(labels), len(s),
                )
            continue
        codes = np.ascontiguousarray(cat.cat.codes.to_numpy(), dtype=np.int64)
        yield str(col), codes, labels


def count_subsample_rows(n: int, seed: int) -> Optional[np.ndarray]:
    """The sorted row subsample the count pass uses when ``n`` exceeds ``_COUNT_SUBSAMPLE_CAP`` (``None`` below it); one definition for the table and the panel.

    The table's WoE and ``p_rate`` are computed on these rows, so the panel's confidence intervals must use the base rate of the SAME rows, not of all of ``y`` (20-F42).
    """
    if n <= _COUNT_SUBSAMPLE_CAP:
        return None
    row_idx = np.random.default_rng(seed).choice(n, size=_COUNT_SUBSAMPLE_CAP, replace=False)
    row_idx.sort()
    return row_idx


def count_base_rate(y: np.ndarray, seed: int) -> float:
    """``P(y=1)`` over the rows the table's count pass sees (all rows when ``y`` is below the subsample cap)."""
    y = np.ascontiguousarray(np.asarray(y), dtype=np.float64)
    row_idx = count_subsample_rows(y.shape[0], seed)
    y_use = y if row_idx is None else y[row_idx]
    return float(y_use.mean()) if y_use.size else float("nan")


def category_discriminability_table(
    X: Any,
    y: np.ndarray,
    features: Optional[Sequence[str]] = None,
    *,
    top_k: int = 15,
    min_support: int = 30,
    alpha: float = 0.5,
    seed: int = 0,
) -> List[Tuple[str, str, float, int, float]]:
    """Rank ``(feature, level)`` cells by ``|WoE|``: return the top_k as ``(feature, level_label, woe, support, p_rate)``.

    Iterates the categorical columns (caller ``features`` or auto-detected object / category dtype), pulls each as codes, and
    scores every level with :func:`level_woe`. Levels below ``min_support`` are dropped and the total drop count is logged (not
    silently discarded). ``p_rate`` is the raw (unsmoothed) ``P(y=1 | level)``. On a huge frame the count pass runs on a bounded
    ``seed``-seeded row subsample so the pass stays RAM-safe on 100+ GB frames.
    """
    y = np.ascontiguousarray(np.asarray(y), dtype=np.float64)
    n = y.shape[0]
    row_idx = count_subsample_rows(n, seed)
    y_use = y if row_idx is None else y[row_idx]
    base_rate = float(y_use.mean()) if y_use.size else float("nan")

    rows: List[Tuple[str, str, float, int, float]] = []
    dropped = 0
    for name, codes, labels in _iter_categorical_columns(X, features):
        # The length is checked against y BEFORE sampling: after it, ``codes[row_idx]`` is always the cap long, so a longer X slipped through and a
        # shorter one raised a raw IndexError (audit 20-F23).
        if codes.shape[0] != n:
            raise ValueError(f"category_discriminability_table: length mismatch X={codes.shape[0]} y={n}")
        if row_idx is not None:
            codes = np.ascontiguousarray(codes[row_idx])
        # X's row count can diverge from y's (an upstream caller-side mismatch, e.g. a coarse re-scoring pass
        # handing the full-target X alongside a subset y) -- codes come straight from X and stay at X's row
        # count when row_idx is None (small y, below _COUNT_SUBSAMPLE_CAP), so a length mismatch here used to
        # reach ``codes[keep]``/``y_use[keep]`` as a raw boolean-index-shape ``IndexError`` instead of the clear
        # guard the sibling diagnostics (class_structure_matrix / separability_panel) already raise.
        if codes.shape[0] != y_use.shape[0]:
            raise ValueError(f"category_discriminability_table: length mismatch X={codes.shape[0]} y={y_use.shape[0]}")
        n_levels = len(labels)
        woe, tot, pos = level_woe(codes, y_use, n_levels, base_rate, alpha=alpha)
        for lvl in range(n_levels):
            support = int(tot[lvl])
            if support < min_support:
                if support > 0:
                    dropped += 1
                continue
            p_rate = float(pos[lvl] / tot[lvl]) if tot[lvl] > 0 else base_rate
            rows.append((name, str(labels[lvl]), float(woe[lvl]), support, p_rate))

    if dropped:
        logger.info("category_discriminability: dropped %d levels below min_support=%d", dropped, min_support)

    rows.sort(key=lambda r: abs(r[2]), reverse=True)
    if int(top_k) < 1:
        # Silently promoting 0 to 1 answers a different question than the one asked: a caller requesting
        # zero rows got exactly one, which is a wrong result rather than a lenient one.
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    return rows[: int(top_k)]


def _woe_interval(p_rates, supports, base_rate: float, alpha: float):
    """95% WoE interval per level: each level's Wilson interval on P(y=1|level), mapped through the WoE transform.

    WoE is monotone in p, so the transformed Wilson bounds ARE the WoE bounds -- no delta-method approximation, and
    it stays finite at p = 0 or 1 where the raw log-odds would not.
    """
    z = 1.959963984540054
    n = np.where(supports > 0, supports, np.nan)
    denom = 1.0 + (z * z) / n
    centre = (p_rates + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt(p_rates * (1.0 - p_rates) / n + (z * z) / (4.0 * n * n))) / denom
    base = min(max(float(base_rate), 1e-12), 1.0 - 1e-12)
    base_logit = np.log(base / (1.0 - base))

    def _woe_of(prob):
        """WoE of a probability, Laplace-smoothed exactly as ``level_woe`` smooths it so the bar sits in its interval."""
        ps = np.clip((prob * n + alpha) / (n + 2.0 * alpha), 1e-12, 1.0 - 1e-12)
        return np.log(ps / (1.0 - ps)) - base_logit

    return _woe_of(np.clip(centre - half, 0.0, 1.0)), _woe_of(np.clip(centre + half, 0.0, 1.0))


def category_discriminability_panel(
    X: Any,
    y: np.ndarray,
    features: Optional[Sequence[str]] = None,
    *,
    top_k: int = 15,
    min_support: int = 30,
    alpha: float = 0.5,
    seed: int = 0,
) -> PanelSpec:
    """Horizontal signed-WoE bar of the top_k ``feature=level`` cells (green => tilts to y=1, red => to y=0), zero line at WoE=0."""
    rows = category_discriminability_table(X, y, features, top_k=top_k, min_support=min_support, alpha=alpha, seed=seed)
    if not rows:
        # Say WHY the chart is empty, in a text panel. A single zero-height bar labelled
        # "(no level above min_support)" rendered as full-size EMPTY axes spanning a meaningless
        # -0.04..0.04 range, and repeated the figure's own suptitle as its panel title -- three ways of
        # showing nothing. The reader needs the reason and the knob to turn, not a blank grid.
        return AnnotationPanelSpec(
            text=(
                f"No categorical level cleared min_support={min_support:,} rows.\n\n"
                "Weight of Evidence compares P(y=1 | level) against the base rate, so a level seen only a\n"
                "handful of times produces a large but meaningless value; min_support exists to suppress\n"
                "exactly that. An empty chart therefore means one of:\n"
                "  - the categorical features are high-cardinality (many rare levels, none frequent), or\n"
                "  - no categorical features were passed at all, or\n"
                f"  - the dataset is smaller than {min_support:,} rows per level.\n\n"
                "Lower min_support to inspect rarer levels (accepting noisier WoE), or group rare levels\n"
                "into an 'other' bucket upstream."
            ),
            title="Nothing cleared min_support",
            fontsize=10,
        )
    cats = tuple(f"{feat}={lbl}  (n={support:_}, p={p_rate:.2f})" for feat, lbl, _woe, support, p_rate in rows)
    vals = np.array([r[2] for r in rows], dtype=np.float64)
    # Ranking every level of every feature by |WoE| is a MAX-SELECTION over hundreds of estimates, so the top bar is
    # biased away from zero by the selection itself. Each bar's own 95% interval says whether the level is
    # distinguishable from the base rate at all; the counts come free from level_woe.
    _y = np.asarray(y, dtype=np.float64).ravel()
    _base = count_base_rate(_y, seed) if _y.size else 0.5
    supports = np.array([float(r[3]) for r in rows], dtype=np.float64)
    p_rates = np.array([float(r[4]) for r in rows], dtype=np.float64)
    lo_woe, hi_woe = _woe_interval(p_rates, supports, _base, alpha)
    n_straddling = int(np.sum((lo_woe <= 0.0) & (hi_woe >= 0.0)))
    _straddle_txt = (
        f"{n_straddling} of {len(rows)} intervals straddle 0 (consistent with the base rate); " if n_straddling else "every interval excludes 0, but "
    )
    _sel_note = "\n" + _straddle_txt + ("the top bar is the max over every level screened, so its magnitude is biased away from 0")
    # Per-bar signed color: the bar direction already encodes the sign (positive extends right of the 0 line), the color
    # reinforces which class the level tilts toward. Kept as a per-bar tuple so a signed-aware renderer can color each bar.
    colors = tuple(_POS_COLOR if v >= 0.0 else _NEG_COLOR for v in vals)
    return BarPanelSpec(
        categories=cats,
        values=vals,
        value_err=(np.clip(vals - lo_woe, 0.0, None), np.clip(hi_woe - vals, 0.0, None)),
        # The figure's suptitle already names the chart; repeating it here spends the panel's one title line on a
        # word the reader has just read, instead of on what the bars encode.
        title=("Signed |WoE|: green => y=1, red => y=0; label = support n + P(y=1|level)" + _sel_note),
        xlabel="Weight of Evidence  ln[ (p/(1-p)) / (base/(1-base)) ]",
        ylabel="feature=level",
        orientation="horizontal",
        # Same reason as slice_finder: the title promises "(n=..., p=...)" at the end of every label.
        label_keep_tail=18,
        colors=colors,
        hline=(0.0, "black", "WoE = 0 (base rate)"),
    )


def compose_category_discriminability_figure(
    X: Any,
    y: np.ndarray,
    features: Optional[Sequence[str]] = None,
    *,
    top_k: int = 15,
    min_support: int = 30,
    alpha: float = 0.5,
    seed: int = 0,
    suptitle: str = "Category discriminability (|WoE|)",
) -> FigureSpec:
    """One-panel FigureSpec wrapping :func:`category_discriminability_panel`."""
    panel = category_discriminability_panel(X, y, features, top_k=top_k, min_support=min_support, alpha=alpha, seed=seed)
    # Height grows with the bar count; the degenerate branch returns a TEXT panel with no ``categories``, and
    # a tall figure would only stretch a short message over empty space.
    _cats = getattr(panel, "categories", None)
    height = max(5.0, 0.5 * len(_cats) + 2.0) if _cats else 3.5
    how_to_read = (
        "Weight of Evidence per feature=level: ln[ odds(y=1 | level) / odds(y=1 | overall) ]. Positive (green) "
        "means the level tilts toward y=1, negative (red) toward y=0, and 0 means the level carries no signal "
        "beyond the base rate. Bar LENGTH is effect size in log-odds, roughly additive, so +0.7 is about a "
        "2x odds shift. Each label carries the level's support n and its raw P(y=1|level); a long bar on a small "
        "n is the one to distrust, which is what min_support screens for. Levels are ranked by |WoE|, so this "
        "shows the strongest tilts, not every level."
    )
    return FigureSpec(suptitle=suptitle, panels=((panel,),), figsize=(10.0, height), caption=how_to_read if _cats else "")


__all__ = [
    "level_woe",
    "category_discriminability_table",
    "category_discriminability_panel",
    "compose_category_discriminability_figure",
]
