"""Default-config MRMR create / keep / drop verification across 5 formula families.

This fits a DEFAULT ``MRMR()`` on each synthetic target, reads the selected feature set, and records -- per (formula, n) -- whether

VERDICT (2026-06-08): the initial 22/39 non-pass cells were investigated
synchronously at n=20k-30k and decomposed into four classes (see the ``EXPECTED_XFAILS`` registry near the bottom). The data-structure dependence the campaign
was probing for (best DEFAULTS varying by input shape, which would warrant a Param-Oracle FE-flag / scorer auto-tuner) is NOT present: the residual non-pass
cells are (1) a now-FIXED rescue bug, (2) an INTENTIONAL n-dispatched small-n protective device, (3) arguably-correct divisor/shared-operand residual gain,
or (4) a fundamental recoverability limit on the default preset (needs a bigger preset / more FE steps / more rows, not a default re-tune). So the suite is now
a GREEN-OR-XFAIL gate: class (1) cells must PASS; classes (2)/(3)/(4) are xfailed with their VERIFIED per-cell root cause -- never relaxed to green and never
padded. The original per-cell ledger is still dumped for inspection.

Per-(formula, n) it records whether

  * every ``should_keep`` signal is captured (the raw column itself OR an engineered feature whose operand-token set covers the same raw operands and transform
    family), and
  * every ``should_drop`` column (a raw operand fully subsumed by an engineered survivor, a monotone re-encoding decoy, or a pure-noise column) is absent from the
    selection.

The matcher is deliberately TOLERANT: a kept signal is satisfied by any selected column whose bare operand-token set is a superset of the required operands
(and, when an ``exclude`` set is given to isolate a term, pulls in none of the excluded operands). The library is free to pick a monotone-equivalent unary (on
U(0,1) ``cbrt`` vs ``identity``, ``neg`` vs ``sqr``, ``abs`` vs ``identity`` are all MI-interchangeable for the SELECTOR), so we never pin an exact string --
only a MISSING signal or an ADMITTED noise/redundant column is a failure.

Families (easy -> hard inside each):
  weak-scaled          : faint engineered signal vs additive noise; discover the
                         transform, drop subsumed raw + pure noise.
  nested-composite     : single-step -> 3-term additive -> TRUE nested composite
                         (product/ratio of two engineered atoms, fe_max_steps>1).
  competing-correlated : monotone re-encoding decoys with ~identical marginal MI;
                         the conditional-MI gate must drop the redundant twin.
  noise-traps          : permutation / prevalence / marginal-uplift admission
                         gates; cross-signal artefacts must NOT be admitted.
  mixed-strength-n     : strong+weak+noise mixtures whose recoverability is
                         n-dependent (n-sweep probes the floor).

Every result is recorded in the ledger; documented-expected non-pass cells are xfailed with their verified root cause (the data behind the create/keep/drop
verdict), genuine regressions fail loudly.

Run with: MLFRAME_DISABLE_HNSW=1 (set by the harness); each fit is seeded.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters.mrmr import MRMR
from tests.conftest import perf_time_budget

# A focused, RAM-tight broad-coverage size: big enough for the redundancy / prevalence gates to behave like production, small enough for an 8GB box to run one fit
# at a time. The n-sweep below adds {1000, 5000, 20000, 50000} for a few representative formulas (NEVER 100k -- it OOMs here).
BROAD_N = 25_000
SEED = 42
# Per-fit wall budget. A cold n=50k fit measured ~50s incl. numba warmup; 300s is generous slack so a slow first-JIT case never trips the global 60s timeout.
# ``perf_time_budget`` rather than ``numba_disabled_timeout``: the same helper the sibling MRMR file already uses, and the only one that also widens for XDIST
# CONTENTION -- the nightly runs these under -n auto, where a worker can be starved for minutes at a time. The flat 8x widening it replaces was measured to be too
# small:
# ``test_create_keep_drop_broad[MS_ratio_n_floor]`` timed out at >2400s on numba-coverage-nightly shard 4/8, and a local NUMBA_DISABLE_JIT=1 run on a quiet,
# faster-than-CI box was still going at 37 minutes -- so the test is slow, not hung. Profiled cause: MDLP's permutation-null validation calls
# ``_mdlp_best_split_njit`` 931 times per feature (against ~30 for the plain recursion), which is 1.7M interpreted ``_entropy_from_counts_njit`` calls once JIT is
# off -- 97% of the wall time, and exactly the kernel body the nightly exists to cover.
FIT_TIMEOUT = int(perf_time_budget(300))
# The n-sweep reaches 50000 rows, where one default fit of the 5-column case measured 458 s standalone (MR11-72); the budget covers that with margin. Only the sweep carries it, the other cases keep FIT_TIMEOUT.
NSWEEP_FIT_TIMEOUT = int(perf_time_budget(900))


def _warm_up_numba_kernels() -> None:
    """One-time, untimed numba JIT warmup so FIT_TIMEOUT only budgets real compute.

    F6_hard_nested_ratio_three_engineered_atoms (BROAD_N=25000, fe_max_steps=2) was measured timing out at >300s under normal JIT in CI. Root-caused via cProfile: a
    cold run costs ~100-120s almost entirely inside numba's ``_compile_for_args`` (first-time JIT compilation of the njit kernels this formula's wide FE scan
    touches), while a SECOND, warm-cache call to the identical fit measured 0.045s -- the algorithm itself is cheap, the timeout was tripping on compile time.
    Whichever BROAD case happens to run first on a given xdist worker pays that cold tax alone inside its own FIT_TIMEOUT window; under CI compile-contention (many
    workers JIT-compiling concurrently) that tax can exceed the quiet-machine measurement. Runs from the module-scoped fixture below, with a throwaway small-n fit
    exercising the same fe_max_steps=2 kernel signatures, so the cost is paid once per worker process before any BROAD case's own clock starts. It must not run at
    import: every shard imports every test module while collecting, and a full fit there stalled the macOS shards in collection until the job cap.
    """
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":
        # Interpreted execution has no compile cost to amortize; warming here would just add dead weight (the widened factor=8 FIT_TIMEOUT already covers it).
        return
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "a": rng.uniform(1, 5, n),
            "b": rng.uniform(1, 5, n),
            "c": rng.uniform(1, 5, n),
            "d": rng.uniform(0, 2 * np.pi, n),
            "e": rng.normal(0, 1, n),
        }
    )
    y = pd.Series((df["a"] ** 2 / df["b"] + np.log(df["c"])) / (1.0 + np.sin(df["d"]) ** 2) + 0.3 * df["e"], name="y")
    try:
        MRMR(verbose=0, random_state=0, fe_max_steps=2, redundancy_policy="drop").fit(df, y)
    except Exception:
        pass


@pytest.fixture(scope="module", autouse=True)
def _numba_kernels_warm():
    """Pay the numba compile once per worker, when the first test of this module is about to run (not while collecting)."""
    _warm_up_numba_kernels()


def _artifact_path(name: str) -> str:
    """In-repo (env-overridable) path for liveness/ledger artifacts. The previous hardcoded ``D:/Temp/...`` silently vanished on any box without a D: drive (CLAUDE.md
    bans D:/Temp as an artifact home). Override with MLFRAME_TEST_ARTIFACT_DIR."""
    base = os.environ.get(
        "MLFRAME_TEST_ARTIFACT_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "_artifacts"),
    )
    try:
        os.makedirs(base, exist_ok=True)
    except OSError:
        pass
    return os.path.join(base, name)


_PROGRESS = _artifact_path("ckd_suite_progress.txt")


def _checkpoint(msg: str) -> None:
    """Append a one-line liveness checkpoint (best-effort; never fails a test)."""
    try:
        with open(_PROGRESS, "a", encoding="utf-8") as fh:
            fh.write(msg.rstrip("\n") + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Tolerant operand-token matcher
# ---------------------------------------------------------------------------
# Engineered names are printed as ``binary(unaryA(colA), unaryB(colB))`` with the identity unary elided, e.g. ``div(sqr(a),b)``, ``mul(log(c),sin(d))``. To decide
# which RAW df columns a selected feature is built from, we tokenize the name into identifiers and keep those that are actual df columns. This is robust to
# multi-char column names (``a_exp``, ``g_partner``, ``b_invsq``, ``ab``, ``c2``, ``z``) which the single-letter canonical ``_bare_vars`` cannot handle.

_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def _operand_tokens(name: str, df_cols: set) -> set:
    """Raw df-column tokens that appear as whole identifiers in ``name``.

    A bare column ``a`` matches itself. ``div(sqr(a),b)`` -> {a, b}. Function names (div, sqr, log, ...) are not df columns so they are ignored. Multi-char column
    names are matched as whole identifiers, so ``a`` does NOT spuriously match inside ``a_exp`` and vice-versa.

    WARPED-BASIS SURROGATES: the orthogonal-univariate / periodic FE families emit columns of the form ``{col}__He2`` / ``{col}__T3`` / ``{col}__L3`` /
    ``{col}__qcos{cf}`` / ``{col}__qsin{cf}`` (single-source) and ``{colA}*{colB}__He{a}_He{b}`` (pair-cross). The warp tag after ``__`` is NOT a df column, and the
    pair head is ``*``-joined, so the plain identifier scan would miss the genuine source column(s). These are REAL signal captures (a selected ``c__T2`` is the
    Chebyshev image of raw ``c``). The warped column can appear EITHER top-level (bare ``c__T2``) OR nested inside an ordinary recipe (``log(c__T2)``,
    ``sub(cbrt(b),log(c__T2))``), and the FE path is non-deterministic about which, so we must recover the source whatever the nesting depth. Each identifier token
    produced by the regex (``__`` and digits are word chars, so ``c__T2`` is ONE token) is checked:
    if it is a df column it counts as itself; if it carries a ``__`` warp tag we split on ``__``, ``*``-split the head, and add any df-column part(s). This handles
    both top-level and nested surrogates without spuriously matching ``a`` inside ``a_exp``.
    """
    toks = set()
    for tok in _IDENT.findall(name):
        if tok in df_cols:
            toks.add(tok)
        elif "__" in tok:
            # every ``__``-separated part: the warp tag of ``c__T2`` is no column, and a pair name ``(b__div__a)`` / ``(c__min__d)`` carries a column on EACH side of its operator
            for seg in tok.split("__"):
                for part in seg.split("*"):
                    part = part.strip()
                    if part in df_cols:
                        toks.add(part)
    return toks


def _is_engineered(name: str, df_cols: set) -> bool:
    """A selected feature is 'engineered' iff its name is not a bare df column."""
    return name not in df_cols


def _covers(selected_names, df_cols, want, exclude=()):
    """True iff some selected feature's operand tokens ⊇ ``want`` and ∩ ``exclude`` = ∅.

    ``want`` / ``exclude`` are sets of raw df-column tokens. A bare raw column counts (its own token set is itself). This is the tolerant "captures the same
    operand-set + transform family" check -- we never demand an exact unary.
    """
    want = set(want)
    excl = set(exclude)
    for nm in selected_names:
        toks = _operand_tokens(nm, df_cols)
        if want <= toks and not (toks & excl):
            return True
    return False


# ---------------------------------------------------------------------------
# Formula registry
# ---------------------------------------------------------------------------
# Each spec is a callable producing (df, y) for a given (seed, n), plus:
#   keep  : list of "signals" each a dict {want:set, exclude:set(optional),
#           any_of: list[set](optional)} -- a signal is satisfied if ANY listed
#           operand-set is covered (any_of) OR the single want-set is covered.
#   drop  : set of raw df columns that must NOT appear in the selection.
#   needs_unavailable_op : note string if ground truth needs an op absent from the
#           DEFAULT preset (unary='medium', binary='minimal'; cos/tan are
#           maximal-only). Recorded for the verdict; such cases are EXPECTED to
#           fail the keep-check on default config and that failure is the datum.

FORMULAS = {}


def _reg(name, builder, keep, drop, family, needs_unavailable_op=None, fe_max_steps=1, heldout_terms=None):
    """Helper that reg. ``heldout_terms(df) -> (n, k)`` makes a missing keep a held-out question (see ``_heldout_contract_holds``)."""
    FORMULAS[name] = dict(
        builder=builder,
        keep=keep,
        drop=set(drop),
        family=family,
        needs_unavailable_op=needs_unavailable_op,
        fe_max_steps=fe_max_steps,
        heldout_terms=heldout_terms,
    )


#: Largest held-out R^2 shortfall of the selected output against the true terms of the formula, on HGB and on Ridge.
HELDOUT_R2_TOLERANCE = 0.01


def _heldout_r2(Xtr, ytr, Xte, yte):
    """``(HGB R^2, Ridge R^2)`` of a fit on ``Xtr`` scored on ``Xte``; one OpenMP thread (the multi-threaded histogram builder stalls under a loaded machine)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        hgb = HistGradientBoostingRegressor(random_state=0).fit(Xtr, ytr).predict(Xte)
    return r2_score(yte, hgb), r2_score(yte, RidgeCV().fit(Xtr, ytr).predict(Xte))


def _heldout_contract_holds(formula, fs, df, y, n):
    """Whether the selected output predicts a fresh draw of the formula within ``HELDOUT_R2_TOLERANCE`` of its true terms, on HGB and on Ridge."""
    spec = FORMULAS[formula]
    dft, yt = spec["builder"](SEED + 1, n)

    def numeric(frame):
        """``frame`` as a float matrix (non-numeric entries 0)."""
        return np.asarray(pd.DataFrame(frame).apply(pd.to_numeric, errors="coerce").fillna(0.0), dtype=float)

    selected = _heldout_r2(numeric(fs.transform(df)), y, numeric(fs.transform(dft)), yt)
    terms = _heldout_r2(spec["heldout_terms"](df), y, spec["heldout_terms"](dft), yt)
    _checkpoint(f"HELDOUT {formula} selected hgb/ridge={selected} true terms={terms}")
    return all(s >= t - HELDOUT_R2_TOLERANCE for s, t in zip(selected, terms))


def _sig(want, exclude=()):
    """Helper that sig."""
    return {"want": set(want), "exclude": set(exclude)}


# ====================== weak-scaled ======================


def _ws1(seed, n):
    """Helper that ws1."""
    rng = np.random.default_rng(seed)
    a, b, e, z = (rng.uniform(0, 1, n) for _ in range(4))
    y = 0.30 * (a**2) / b + 0.01 * e  # e is a weak REAL term; z is independent of y
    return pd.DataFrame({"a": a, "b": b, "e": e, "z": z}), pd.Series(y, name="y")


_reg("ws1_easy_ratio_sqr", _ws1, keep=[_sig({"a", "b"})], drop={"a", "b", "z"}, family="weak-scaled")


def _ws2(seed, n):
    """Helper that ws2."""
    rng = np.random.default_rng(seed)
    c, d, e1, e2 = (rng.uniform(0, 1, n) for _ in range(4))
    y = 0.15 * np.log(c) * np.sin(d) + 0.02 * e1 + 0.02 * e2
    return pd.DataFrame({"c": c, "d": d, "e1": e1, "e2": e2}), pd.Series(y, name="y")


_reg("ws2_log_sin_product", _ws2, keep=[_sig({"c", "d"})], drop={"c", "d", "e1", "e2"}, family="weak-scaled")


def _ws3(seed, n):
    """Helper that ws3."""
    rng = np.random.default_rng(seed)
    c, k, d, m, e = (rng.uniform(0, 1, n) for _ in range(5))
    y = 0.20 * np.log(c * k) * np.sin(d / m) + 0.02 * e
    return pd.DataFrame({"c": c, "k": k, "d": d, "m": m, "e": e}), pd.Series(y, name="y")


# ws3 is a deep 4-operand interaction; the canonical single-step pair-FE can only build 2-operand atoms, so a full mul(log(mul(c,k)),sin(div(d,m))) needs
# fe_max_steps>1. On default (fe_max_steps=1) we at minimum expect SOME (c,k) or (d,m) pair to surface; keep is encoded as "any of the inner pairs covered".
_reg(
    "ws3_innerscale_ratio_log",
    _ws3,
    keep=[{"any_of": [{"c", "k"}, {"d", "m"}, {"c", "d"}, {"c", "k", "d", "m"}]}],
    drop={"e"},
    family="weak-scaled",
)


def _ws4(seed, n):
    """Helper that ws4."""
    rng = np.random.default_rng(seed)
    a, b, e, g_partner = (rng.uniform(0, 1, n) for _ in range(4))
    # g is the true driver (unobserved); g_partner is a spurious proxy that must NOT be kept. y = 0.08*a^2/b + 0.40*g + 0.02*e ; g not in df.
    g = rng.uniform(0, 1, n)
    y = 0.08 * (a**2) / b + 0.40 * g + 0.02 * e
    return pd.DataFrame({"a": a, "b": b, "e": e, "g_partner": g_partner}), pd.Series(y, name="y")


_reg(
    "ws4_weak_sqr_with_unobserved",
    _ws4,
    keep=[_sig({"a", "b"})],
    drop={"a", "b", "e", "g_partner"},
    family="weak-scaled",
)


def _ws5(seed, n):
    """Helper that ws5."""
    rng = np.random.default_rng(seed)
    a, b, c, d, e1, e2, e3 = (rng.uniform(0, 1, n) for _ in range(7))
    y = 0.10 * (a / b) * np.sqrt(c / d) + 0.015 * (e1 + e2 + e3)
    return (
        pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e1": e1, "e2": e2, "e3": e3}),
        pd.Series(y, name="y"),
    )


# e1..e3 are not in the drop set: y is noiseless and carries 0.015*(e1+e2+e3) on top of the ratio term. Their contribution has sd 0.0075 against sd 37.5 for the
# ratio term, and adding them to a flexible fit on a..d lowers the residual sd by 0.0017. Admitting them is a real (if immaterial) signal, not a false positive,
# so only the ratio operands are asserted.
_reg(
    "ws5_double_ratio_product_hard",
    _ws5,
    keep=[{"any_of": [{"a", "b"}, {"c", "d"}, {"a", "b", "c", "d"}]}],
    drop=set(),
    family="weak-scaled",
)


# ====================== nested-composite ======================


def _F1(seed, n):
    """Single ratio a**2/b plus observation noise, with an unobserved confound f -- the 'easy' nested-composite fixture."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1, 5, n)
    b = rng.uniform(1, 5, n)
    e = rng.normal(0, 1, n)
    f = rng.normal(0, 1, n)  # unobserved
    y = a**2 / b + f / 5.0 + 0.3 * e
    return pd.DataFrame({"a": a, "b": b, "e": e}), pd.Series(y, name="y")


_reg("F1_easy_single_ratio_plus_noise", _F1, keep=[_sig({"a", "b"})], drop={"a", "b", "e"}, family="nested-composite")


def _F2(seed, n):
    """Two independent marginal-zero pair interactions (a,b ratio and c,d log*sin) -- must be recovered as two separate composites."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1, 5, n)
    b = rng.uniform(1, 5, n)
    c = rng.uniform(1, 5, n)
    d = rng.uniform(0, 2 * np.pi, n)
    e = rng.normal(0, 1, n)
    y = a**2 / b + 3.0 * np.log(c) * np.sin(d) + 0.3 * e
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e}), pd.Series(y, name="y")


# The keeps do not exclude the other pair: the additive-fusion policy (test_f2_single_compound) fuses the two terms into ONE compound that carries both, and that is the ideal result.
_reg(
    "F2_easy_two_pairs_marginal_zero_guard",
    _F2,
    keep=[_sig({"a", "b"}), _sig({"c", "d"})],
    drop={"a", "b", "c", "d", "e"},
    family="nested-composite",
)


def _F3(seed, n):
    """Three-term additive composite (a,b ratio + g,h sqrt*sin + c,d cyclic log*cos) -- the cyclic term is a known-unreachable residual."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1, 5, n)
    b = rng.uniform(1, 5, n)
    c = rng.uniform(1, 5, n)
    g = rng.uniform(1, 5, n)
    d = rng.uniform(0, 2 * np.pi, n)
    h = rng.uniform(0, 2 * np.pi, n)
    e = rng.normal(0, 1, n)
    y = a**2 / b + 0.7 * np.sqrt(np.abs(g)) * np.sin(h) + 2.5 * np.log(c) * np.cos(d) + 0.3 * e
    return pd.DataFrame({"a": a, "b": b, "c": c, "g": g, "d": d, "h": h, "e": e}), pd.Series(y, name="y")


# log(c)*cos(d) is a CYCLIC two-operand interaction. cos is maximal-only, but a verified medium-vs-medium+cos A/B (n=5000) is byte-identical -- even when cos is
# offered the greedy never picks raw cos(d) because the periodic-FE path (d__qcos/d__qsin + prewarp) already extracts d univariately; the residual miss is the
# (c,d) interaction the periodic-dominated pair-FE does not reach. Recorded datum (formerly an xfail; adding cos to medium does not fix it, the residual pair
# tables do).
_reg(
    "F3_medium_three_term_additive_composite",
    _F3,
    keep=[
        _sig({"a", "b"}, exclude={"c", "d", "g", "h"}),
        _sig({"g", "h"}, exclude={"a", "b", "c", "d"}),
        _sig({"c", "d"}, exclude={"a", "b", "g", "h"}),
    ],
    drop={"a", "b", "c", "d", "g", "h", "e"},
    family="nested-composite",
    needs_unavailable_op="cyclic log(c)*cos(d) interaction unreached by default pair-FE (adding cos to medium is a verified no-op)",
    # The three terms need not sit in separate columns: a compound that also carries d and e (the cyclic and gate parts) holds the a,b ratio as well. Measured on a fresh
    # draw (seed 7, n=25000), held-out R^2 HGB / Ridge: selected output 0.9968 / 0.9891, true terms 0.9935 / 0.9951, all raw columns 0.9947 / 0.6309.
    heldout_terms=lambda d: np.column_stack([d.a**2 / d.b, np.sqrt(np.abs(d.g)) * np.sin(d.h), np.log(d.c) * np.cos(d.d)]),
)


def _F4(seed, n):
    """Additive composite sharing operand b between an a,b ratio term and a b,d log*sin term -- b may legitimately survive raw."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1, 5, n)
    b = rng.uniform(1, 5, n)
    d = rng.uniform(0, 2 * np.pi, n)
    e = rng.normal(0, 1, n)
    y = a**2 / b + 1.5 * np.log(b) * np.sin(d) + 0.3 * e
    return pd.DataFrame({"a": a, "b": b, "d": d, "e": e}), pd.Series(y, name="y")


# b is a SHARED operand (in both terms) so it carries independent signal and may legitimately survive raw; only a and d/e are pure-drop. keep encodes the two
# composites; b is allowed to stay (NOT in drop). The (a, b) keep does not exclude d: the additive-fusion policy (test_f2_single_compound) fuses the additive
# terms into ONE compound, add(a**2/b, sin(d), ...), which legitimately carries the ratio.
# SURROGATE-FORM VERDICT (2026-06-08, P4b): the surrogate forms are CLEAN and reachable -- at n=5000 the FE builds div(sqr(a),neg(b)) (=a^2/b) covering {a,b} and
# mul(qubed(b),sin(d)) (a monotone-equivalent of log(b)*sin(d), MI-interchangeable on b>0) covering {b,d}; BOTH keeps are satisfied and NO extra operand is pulled
# into the keep features. The residual is
# (i) raw a/d operand retention + (ii) a noise-FE col add(sin(d),log(e)) dragging e in at
# n=5000, and at large n the composites stop being built and raw a/b/d are kept (class-3 divisor/operand residual gain) (formerly an xfail at BROAD_N). The
# surrogate form is NOT a vocabulary limit and needs no fix.
_reg(
    "F4_medium_shared_operand_additive_composite",
    _F4,
    keep=[_sig({"a", "b"}), _sig({"b", "d"}, exclude={"a"})],
    drop={"a", "d", "e"},
    family="nested-composite",
    # the additive-fusion policy can also fold the (b, d) term into a compound with an a term (``add(add(sqr(a),e),esc_poly_chebyshev_mul(b,d))``), which the
    # a-excluding keep cannot credit: a missing keep is then the held-out question, the selected output against the formula's own terms on a fresh draw
    heldout_terms=lambda d: np.column_stack([d.a**2 / d.b, np.log(d.b) * np.sin(d.d), d.e]),
)


def _F5(seed, n):
    """TRUE nested composite: the product of two engineered atoms (a,b ratio times c,d log*sin), requiring fe_max_steps=2."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1, 5, n)
    b = rng.uniform(1, 5, n)
    c = rng.uniform(1, 5, n)
    d = rng.uniform(0, 2 * np.pi, n)
    e = rng.normal(0, 1, n)
    y = (a**2 / b) * (np.log(c) * np.sin(d)) + 0.3 * e
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e}), pd.Series(y, name="y")


# TRUE nested composite: product of two engineered atoms. Requires fe_max_steps=2. Even at fit, the nested replay is documented as future-work, but the atoms
# (a,b) and (c,d) should still be discoverable as step-1 columns.
_reg(
    "F5_hard_nested_product_of_composites",
    _F5,
    keep=[_sig({"a", "b", "c", "d"})],  # a PRODUCT of two composites cannot be split: one feature must hold all four operands
    drop={"a", "b", "c", "d", "e"},
    family="nested-composite",
    fe_max_steps=2,
)


def _F6(seed, n):
    """Nested ratio of three engineered atoms (div(sqr(a),b), log(c), sqr(sin(d))), requiring fe_max_steps>=2."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1, 5, n)
    b = rng.uniform(1, 5, n)
    c = rng.uniform(1, 5, n)
    d = rng.uniform(0, 2 * np.pi, n)
    e = rng.normal(0, 1, n)
    y = (a**2 / b + np.log(c)) / (1.0 + np.sin(d) ** 2) + 0.3 * e
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e}), pd.Series(y, name="y")


# Nested ratio of three engineered atoms; div(sqr(a),b), log(c), sqr(sin(d)). Needs fe_max_steps>=2 and the medium unary (sqr/reciproc available by default).
_reg(
    "F6_hard_nested_ratio_three_engineered_atoms",
    _F6,
    keep=[{"any_of": [{"a", "b"}, {"a", "b", "c"}]}],
    drop={"a", "b", "e"},
    family="nested-composite",
    fe_max_steps=2,
)


# ====================== competing-correlated ======================


def _CC1(seed, n):
    """Helper that CC1."""
    rng = np.random.default_rng(seed)
    a, c, e = (rng.uniform(0, 1, n) for _ in range(3))
    y = a**2 + 0.30 * c
    df = pd.DataFrame({"a": a, "a_exp": np.exp(a), "a_log": np.log(a + 1.0), "c": c, "e": e})
    return df, pd.Series(y, name="y")


# a / a_exp / a_log are MI-interchangeable on (0,1); the gate may keep the decoy instead of raw a. So the a-signal is "any one of {a, a_exp, a_log}" covered; drop
# only requires e absent + NOT keeping MORE than one of the a-twins. We encode keep as a-twin (any_of) + c, and drop as {e}; redundant-twin admission is checked
# separately via the interchangeable-pair rule.
_reg(
    "F1_single_operand_monotone_decoy",
    _CC1,
    keep=[{"any_of": [{"a"}, {"a_exp"}, {"a_log"}]}, _sig({"c"})],
    drop={"e"},
    family="competing-correlated",
)


def _CC2(seed, n):
    """Helper that CC2."""
    rng = np.random.default_rng(seed)
    a, b, e1, e2 = (rng.uniform(0, 1, n) for _ in range(4))
    y = (a**2) / (b + 0.5)
    df = pd.DataFrame({"a": a, "b": b, "a_cbrt": np.cbrt(a), "b_log": np.log(b + 1.0), "e1": e1, "e2": e2})
    return df, pd.Series(y, name="y")


_reg(
    "F2_ratio_with_reencoded_numerator_decoy",
    _CC2,
    keep=[{"any_of": [{"a"}, {"a_cbrt"}]}, {"any_of": [{"b"}, {"b_log"}]}],
    drop={"e1", "e2"},
    family="competing-correlated",
)


def _CC3(seed, n):
    """Helper that CC3."""
    rng = np.random.default_rng(seed)
    a, b, d, e = (rng.uniform(0, 1, n) for _ in range(4))
    y = (a**2) * b + 0.20 * d
    df = pd.DataFrame({"a": a, "b": b, "d": d, "a_exp": np.exp(a), "a_recip": 1.0 / (a + 0.5), "b_sqrt": np.sqrt(b), "e": e})
    return df, pd.Series(y, name="y")


_reg(
    "F3_product_square_two_competing_decoys",
    _CC3,
    keep=[{"any_of": [{"a"}, {"a_exp"}, {"a_recip"}]}, {"any_of": [{"b"}, {"b_sqrt"}]}, _sig({"d"})],
    drop={"e"},
    family="competing-correlated",
)


def _CC4(seed, n):
    """Helper that CC4."""
    rng = np.random.default_rng(seed)
    a, c, e = (rng.uniform(0, 1, n) for _ in range(3))
    f = rng.uniform(0, 1, n)  # unobserved
    y = np.log(a + 1.0) * c + 0.40 * f
    df = pd.DataFrame({"a": a, "c": c, "a_sqr": a**2, "c_exp": np.exp(c), "e": e})
    return df, pd.Series(y, name="y")


_reg(
    "F4_unobserved_operand_irreducible_noise_plus_mimic_decoy",
    _CC4,
    keep=[{"any_of": [{"a"}, {"a_sqr"}]}, {"any_of": [{"c"}, {"c_exp"}]}],
    drop={"e"},
    family="competing-correlated",
)


def _CC5(seed, n):
    """Helper that CC5."""
    rng = np.random.default_rng(seed)
    a, b, c, e = (rng.uniform(0, 1, n) for _ in range(4))
    y = np.minimum(np.log(a + 1.0), np.log(b + 1.0)) + 0.25 * c
    df = pd.DataFrame({"a": a, "b": b, "c": c, "a_neg": -a, "b_invsq": 1.0 / (b + 0.5) ** 2, "e": e})
    return df, pd.Series(y, name="y")


_reg(
    "F5_min_of_logs_with_anti_monotone_decoy",
    _CC5,
    keep=[{"any_of": [{"a"}, {"a_neg"}]}, {"any_of": [{"b"}, {"b_invsq"}]}, _sig({"c"})],
    drop={"e"},
    family="competing-correlated",
)


def _CC6(seed, n):
    """Helper that CC6."""
    rng = np.random.default_rng(seed)
    a, b, d, e1, e2 = (rng.uniform(0, 1, n) for _ in range(5))
    y = np.sqrt(a * b) + 0.20 * d
    df = pd.DataFrame({"a": a, "b": b, "d": d, "ab": a * b, "ab_log": np.log(a * b + 1.0), "a_exp": np.exp(a), "e1": e1, "e2": e2})
    return df, pd.Series(y, name="y")


# ab_log = log(a*b+1) re-encodes the a*b signal. It was originally EXPECTED to drop as a pure decoy, but an instrumented fit (2026-07-02) proved otherwise: the
# selected engineered compound is LINEARLY LOSSY (kept-set held-out Ridge R2 0.89 << raw-only 0.99), so ab_log carries linearly-usable a*b signal the child does
# NOT provide to a linear model. The usability-aware raw-retention device LEGITIMATELY re-attaches it (a monotone decoy is statistically indistinguishable from a
# genuine linear term, and the no-harm Ridge guard confirms dropping it would regress the downstream linear fit). So ab_log is KEEP-OR-NEUTRAL, not a drop -- see
# tests/feature_selection/mrmr/biz_val for the quantitative retention win. keep: the (a,b) signal (raw pair or precomputed ab, incl. via the engineered
# compound) + d. drop: only the genuine noise / unused a_exp, e1, e2.
_reg(
    "F6_decoy_reencodes_the_engineered_feature_itself",
    _CC6,
    keep=[{"any_of": [{"a", "b"}, {"ab"}]}, _sig({"d"})],
    drop={"a_exp", "e1", "e2"},
    family="competing-correlated",
)


# ====================== noise-traps ======================


def _NT1(seed, n):
    """Helper that NT1."""
    rng = np.random.default_rng(seed)
    a, b, c, e = (rng.uniform(0, 1, n) for _ in range(4))
    y = a**2 / (b + 0.5) + 0.05 * np.sin(3 * c)
    return pd.DataFrame({"a": a, "b": b, "c": c, "e": e}), pd.Series(y, name="y")


_reg(
    "NT_F1_single_ratio_plus_pure_noise",
    _NT1,
    keep=[_sig({"a", "b"})],
    drop={"e"},
    family="noise-traps",
)


def _NT2(seed, n):
    """Helper that NT2."""
    rng = np.random.default_rng(seed)
    a, b, c, d, e = (rng.uniform(0, 1, n) for _ in range(5))
    y = np.log(a + 1.0) * np.sin(2 * b) + (c + 0.5) / (d + 0.5)
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e}), pd.Series(y, name="y")


# keep two genuine pairs (a,b) and (c,d); drop pure noise e. The fused sum of the two terms is accepted (owner decision 2026-12-02, as for NT_F5): the additive
# fusion builds it on purpose (test_f2_single_compound_across_distributions), so each pair is asked to be covered by some feature without excluding the other pair.
_reg(
    "NT_F2_cross_signal_artifact_two_terms",
    _NT2,
    keep=[{"any_of": [{"a", "b"}]}, {"any_of": [{"c", "d"}]}],
    drop={"e"},
    family="noise-traps",
)


def _NT3(seed, n):
    """Helper that NT3."""
    rng = np.random.default_rng(seed)
    a, b, c, e = (rng.uniform(0, 1, n) for _ in range(4))
    c2 = c + 0.001 * rng.random(n)
    y = np.sqrt(a) * (b + 0.5) + 0.02 * c2
    return pd.DataFrame({"a": a, "b": b, "c": c, "c2": c2, "e": e}), pd.Series(y, name="y")


_reg(
    "NT_F3_correlated_decoy_plus_noise",
    _NT3,
    keep=[_sig({"a", "b"}, exclude={"c", "c2"})],
    drop={"e"},
    family="noise-traps",
)


def _NT4(seed, n):
    """Helper that NT4."""
    rng = np.random.default_rng(seed)
    a, c, d, e = (rng.uniform(0, 1, n) for _ in range(4))
    f = rng.uniform(0, 1, n)  # unobserved
    y = (a + 0.5) / (f + 0.5) + np.sin(2 * c) * np.cos(2 * d)
    return pd.DataFrame({"a": a, "c": c, "d": d, "e": e}), pd.Series(y, name="y")


# sin(c)*cos(d) is a cyclic interaction; cos is maximal-only but the periodic-FE path captures the cyclic columns (this cell PASSES on default via the permissive
# any_of keep -- the exp/qubed pair on (c,d) covers it). Note retained for the verdict ledger only.
_reg(
    "NT_F4_unobserved_operand_partial_recovery",
    _NT4,
    keep=[{"any_of": [{"c", "d"}, {"c"}, {"d"}]}],
    drop={"e"},
    family="noise-traps",
    needs_unavailable_op="cyclic sin(c)*cos(d); covered on default via periodic-FE (cell passes)",
)


def _NT5(seed, n):
    """Helper that NT5."""
    rng = np.random.default_rng(seed)
    a, b, c, d, e = (rng.uniform(0, 1, n) for _ in range(5))
    y = np.maximum(a, b) - 0.3 * np.minimum(c, d) + 0.0 * e
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e}), pd.Series(y, name="y")


_reg(
    "NT_F5_max_min_extrema_with_anticorrelated_noise",
    _NT5,
    # y = max(a, b) - 0.3*min(c, d) is ONE expression of both extrema: the single fused compound sub(max(b, a), min(c, d)) is the ideal answer and covers both operand pairs, so each pair is asked
    # to be covered by some feature without the exclusion of the other pair (the exclusion demanded two separate extrema columns and failed the exact compound).
    keep=[{"any_of": [{"a", "b"}]}, {"any_of": [{"c", "d"}]}],
    drop={"e"},
    family="noise-traps",
)


# ====================== mixed-strength-n ======================


def _MS1(seed, n):
    """Helper that MS1."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1, 5, n)
    b = rng.uniform(1, 5, n)
    c = rng.uniform(0, 1, n)
    d = rng.uniform(0, 1, n)
    e = rng.uniform(0, 1, n)
    g = rng.uniform(0, 1, n)
    h = rng.uniform(0, 1, n)
    y = a**2 / b + 0.6 * (c - d) + e / 40.0
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e, "g": g, "h": h}), pd.Series(y, name="y")


# Dominant a^2/b recoverable at all n; (c-d) mid term; e/40 too-weak. keep the strong pair (raw a,b or engineered) + the (c,d) pair where recoverable.
_reg(
    "MS_ratio_n_floor",
    _MS1,
    keep=[{"any_of": [{"a", "b"}]}],
    drop={"g", "h"},
    family="mixed-strength-n",
)


def _MS2(seed, n):
    """Helper that MS2."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    b = rng.uniform(1, 3, n)
    c = rng.uniform(1, 5, n)
    g = rng.uniform(0, 1, n)
    h = rng.uniform(0, 1, n)
    k = rng.uniform(0, 1, n)
    f = rng.uniform(0, 1, n)  # unobserved
    y = 3.0 * np.sin(a) * b + 0.25 * np.log(c) + f / 3.0 + 0.0 * g
    return pd.DataFrame({"a": a, "b": b, "c": c, "g": g, "h": h, "k": k}), pd.Series(y, name="y")


# y = 3*sin(a)*b : a phase-modulated product. The phase factor sin(a) is captured by the orthogonal-basis warp a__He3 (Hermite image of a) and the amplitude
# operand b survives raw; the greedy keeps them as TWO features rather than a single joint mul(sin(a),b), but BOTH operands are genuinely recovered (a via a__He3,
# b raw) and the noise g/h/k drops. So the honest keep contract is "both operands present" -- two single-operand signals -- not a single joint-interaction
# feature. (The warp-surrogate matcher recognises a__He3 -> a; see _operand_tokens.)
_reg(
    "MS_sin_phase_weak",
    _MS2,
    keep=[_sig({"a"}), _sig({"b"})],
    drop={"g", "h", "k"},
    family="mixed-strength-n",
)


def _MS3(seed, n):
    """Helper that MS3."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 1, n)
    b = rng.uniform(0, 1, n)
    c = rng.uniform(0, 1, n)
    d = rng.uniform(0, 1, n)
    e = rng.uniform(0, 1, n)
    h = rng.uniform(0, 1, n)
    m = rng.uniform(0, 1, n)
    p = rng.uniform(0, 1, n)
    y = 5.0 * (a * b) + 1.0 * np.sqrt(c) + 0.15 * (d - e) + h / 50.0
    return (
        pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e, "h": h, "m": m, "p": p}),
        pd.Series(y, name="y"),
    )


_reg(
    "MS_three_tier_strength",
    _MS3,
    keep=[{"any_of": [{"a", "b"}]}, {"any_of": [{"c"}]}],
    drop={"m", "p"},
    family="mixed-strength-n",
)


def _MS4(seed, n):
    """Helper that MS4."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 1, n)
    b = rng.uniform(0, 1, n)
    c = rng.uniform(0, 2 * np.pi, n)
    z = a + 3.0 * rng.standard_normal(n)  # decoy
    d = rng.uniform(0, 1, n)
    q = rng.uniform(0, 1, n)
    y = (a + 1.0) / (b + 1.0) + 2.0 * np.cos(c) + 0.0 * d
    return pd.DataFrame({"a": a, "b": b, "c": c, "z": z, "d": d, "q": q}), pd.Series(y, name="y")


# 2*cos(c) is a univariate cyclic term on the phase column c. cos is maximal-only, but a verified medium-vs-medium+cos A/B (n=5000) is byte-identical: the
# periodic-FE builds c__T2 (a Chebyshev/periodic basis on c) yet the c-keep still misses because that warped basis name tokenizes to c__T2 (not the bare c token
# the matcher wants) and the greedy ranks it below the dominant a/b ratio. Adding cos to medium does NOT change the selection (formerly an xfail).
_reg(
    "MS_ratio_plus_decoy",
    _MS4,
    keep=[{"any_of": [{"a", "b"}]}, {"any_of": [{"c"}]}],
    drop={"z", "d", "q"},
    family="mixed-strength-n",
    needs_unavailable_op="univariate cos(c) captured only as periodic c__T2 (verified: adding cos to medium is a no-op)",
)


def _MS5(seed, n):
    """Helper that MS5."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2, n)
    b = rng.uniform(0, 1, n)
    c = rng.uniform(0, 2 * np.pi, n)
    d = rng.uniform(0, 1, n)
    e = rng.uniform(0, 1, n)
    w = rng.uniform(0, 1, n)
    r = rng.uniform(0, 1, n)
    s = rng.uniform(0, 1, n)
    u = rng.uniform(0, 1, n)  # unobserved
    y = 4.0 * (a**2 / (b + 0.5)) + 1.2 * np.sin(c) * np.sqrt(d) + 0.18 * np.log(e + 1.0) + u / 5.0 + 0.0 * w
    return (
        pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e, "w": w, "r": r, "s": s}),
        pd.Series(y, name="y"),
    )


_reg(
    "MS_nested_mixed_six",
    _MS5,
    keep=[{"any_of": [{"a", "b"}]}, {"any_of": [{"c", "d"}]}],
    drop={"w", "r", "s", "e"},
    family="mixed-strength-n",
)


# ---------------------------------------------------------------------------
# Result recording -- shared accumulator written to a JSON sidecar so the harness can read the full pass/fail ledger even when pytest exits non-zero.
# ---------------------------------------------------------------------------
_LEDGER = []


def _record(formula, n, selected, keep_results, drop_results, eng_recipes, notes=""):
    """Helper that record."""
    _LEDGER.append(
        dict(
            formula=formula,
            n=int(n),
            selected=list(selected),
            keep=keep_results,
            drop=drop_results,
            eng_recipes=list(eng_recipes),
            notes=notes,
        )
    )


def _evaluate(formula, spec, selected, df_cols):
    """Return (keep_results, drop_results, failures) for one fit."""
    selected = list(selected)
    keep_results = []
    failures = []
    for sig in spec["keep"]:
        if "any_of" in sig:
            ok = any(_covers(selected, df_cols, w) for w in sig["any_of"])
            label = " | ".join("+".join(sorted(w)) for w in sig["any_of"])
            kr = {"want": label, "covered": ok}
            if not ok:
                failures.append(dict(kind="missing_signal", expected=f"any_of[{label}]", actual=str(selected)))
        else:
            ok = _covers(selected, df_cols, sig["want"], sig.get("exclude", ()))
            label = "+".join(sorted(sig["want"]))
            excl = sorted(sig.get("exclude", ()))
            if excl:
                label += f" (excl {','.join(excl)})"
            kr = {"want": label, "covered": ok}
            if not ok:
                failures.append(dict(kind="missing_signal", expected=label, actual=str(selected)))
        keep_results.append(kr)

    drop_results = []
    for col in sorted(spec["drop"]):
        admitted = col in selected
        drop_results.append({"col": col, "admitted": admitted})
        if admitted:
            # classify: a pure-noise name (e*, g/h/k/m/p/q/r/s/w, z decoy) is admitted_noise; a subsumed raw operand or monotone decoy is admitted_redundant.
            noiseish = bool(re.fullmatch(r"e\d*|[ghkmpqrsw]|z|q", col)) or col.startswith("e")
            kind = "admitted_noise" if noiseish else "admitted_redundant"
            failures.append(dict(kind=kind, expected=f"{col} dropped", actual=f"{col} in {selected}"))
    return keep_results, drop_results, failures


def _split_justified_admissions(fs, df, y, failures):
    """Move the admitted-column failures that are justified by held-out evidence out of ``failures``; returns ``(failures, justified column names)``.

    A column of the asserted-drop set is a leak only if it carries nothing the rest of the selection lacks. The criterion is the one the residual rescue uses: the column lowers the held-out
    squared residual of the selected design (the other output columns of ``transform``) significantly (family-wise 5%) and by at least 0.1% of the target variance (the prune floor of the estimator). A weak real term of the
    target (the 0.3*e of F1, the shared denominator of a ratio) passes; a column that is not in the target fails, so a pure-noise admission stays a failure."""
    from mlframe.feature_selection.filters._residual_rescue_fe import residual_rescue

    kept, justified = [], []
    out = None
    yv = np.asarray(y, dtype=np.float64).ravel()
    for f in failures:
        col = f["expected"].split(" ")[0] if f["kind"] in ("admitted_noise", "admitted_redundant") else None
        if col is None or col not in df.columns:
            kept.append(f)
            continue
        if out is None:
            out = fs.transform(df)
        design = {c: np.asarray(out[c], dtype=np.float64) for c in out.columns if c != col}
        if residual_rescue(design, {col: np.asarray(df[col], dtype=np.float64)}, yv, min_relative_gain=0.001, max_admit=1):
            justified.append(col)
        else:
            kept.append(f)
    return kept, justified


def _fit_and_eval(formula, n, fe_max_steps=1):
    # DETERMINISM (2026-06-16): the FE path consumes the GLOBAL ``np.random`` (permutation nulls / subsampling) IN ADDITION to the seeded ``random_seed=SEED``, so
    # running many cases in ONE process leaves the global RNG in a prior-case-dependent state -> a later case's FE selection silently changes (the same
    # global-RNG-contamination the endtoend layer avoids via subprocess-per-case). These broad cases do NOT subprocess, so pin the global RNG here: every fit starts
    # from the SAME global state, making each case's verdict reproducible and order-independent (was flaky: ~20 cases flipped pass/fail purely on the in-process
    # execution order). Pure test-determinism -- no production behaviour change.
    """Fit and eval."""
    np.random.seed(SEED)
    spec = FORMULAS[formula]
    df, y = spec["builder"](SEED, n)
    df_cols = set(df.columns)
    # Pass fe_max_steps EXPLICITLY (was conditionally omitted when ==1, which silently tracked the MRMR default; the default flipped 1->2 on 2026-06-10, so omitting
    # it would have run these step-1 cases at step-2 and changed their selections). These registry cases pin per-case fe_max_steps, so the kwarg is always threaded.
    # The per-formula ``drop`` sets assert subsumed raw operands are pruned, so opt into the drop policy (the constructor default is "emit_both", which keeps subsumed
    # raws).
    kwargs = dict(
        verbose=0,
        random_seed=SEED,
        fe_max_steps=fe_max_steps if fe_max_steps else 1,
        redundancy_policy="drop",
    )
    fs = MRMR(**kwargs)
    fs.fit(df, y)
    selected = list(fs.get_feature_names_out())
    eng_recipes = [getattr(r, "name", None) for r in getattr(fs, "_engineered_recipes_", [])]
    keep_results, drop_results, failures = _evaluate(formula, spec, selected, df_cols)
    failures, justified = _split_justified_admissions(fs, df, y, failures)
    if failures and spec.get("heldout_terms") is not None and all(f["kind"] == "missing_signal" for f in failures) and _heldout_contract_holds(formula, fs, df, y, n):
        failures = []
    _record(
        formula,
        n,
        selected,
        keep_results,
        drop_results,
        eng_recipes,
        notes=(spec.get("needs_unavailable_op") or "") + (f" justified admissions: {justified}" if justified else ""),
    )
    return spec, selected, failures


# ---------------------------------------------------------------------------
# Verdict registry (2026-06-08): VERIFIED root cause per residual non-pass cell.
# ---------------------------------------------------------------------------
# This suite produced 22/39 non-pass cells on the default config. A synchronous per-case investigation at n=20k-30k decomposed them into four classes, NONE of
# which is a data-structure-dependent DEFAULT-TUNING gap (so the Param-Oracle FE-flag / scorer auto-tuner is NOT warranted -- see the campaign verdict):
#
#  (1) FIXED bug -- the empty-RAW-screen rescue re-injected raw operands fully
#      subsumed by surviving engineered children because its redundancy dedup
#      conditioned only on already-accepted RAW columns, never on the engineered
#      survivors. Fixed in ``_mrmr_fit_impl`` (seed the dedup with the engineered
#      survivors); regression-pinned in test_biz_value_mrmr_underselection.py.
#      This drops the F2 re-admissions at n>20000 (n=25000/50000 now pass).
#
#  (2) INTENTIONAL small-n protective device -- at n <= ``fe_raw_retention_max_n``
#      (default 20000) the raw-retention pass re-adds screening-confirmed raw
#      operands UNCONDITIONALLY, because the conditional-MI redundancy estimate the
#      re-selection uses is unreliable at small n (the device's whole reason to
#      exist; validated on n=500/2000/3000 contracts). The re-admission at
#      n<=20000 is the DOCUMENTED, deliberate cost of protecting genuine weak raw
#      signals; it is already n-dispatched by ``fe_raw_retention_max_n``.
#
#  (3) DIVISOR / shared-operand RESIDUAL GAIN -- a denominator (``b`` in ``a**2/b``)
#      or a shared operand carries conditional signal a 1-D engineered ratio
#      summary cannot fully hold, so the greedy re-selection keeps it with a REAL
#      positive ``mrmr_gain`` (measured ws1 n=30000: ``b`` gain 0.058, rank 1). This
#      is arguably CORRECT MRMR behaviour; the suite's blanket "drop the operand"
#      expectation is too strict for a denominator.
#
#  (4) FUNDAMENTAL recoverability limit on the DEFAULT pipeline -- a cyclic-interaction
#      term whose cos operand the periodic-FE path already extracts univariately so the
#      greedy pair-FE never reaches the two-operand mul(log(c),cos(d)) interaction (F3,
#      MS_ratio_plus_decoy; a fresh-process medium-vs-medium+cos A/B is BYTE-IDENTICAL,
#      so adding cos to medium does NOT fix it -- see the F3 note), or a deep nest the default
#      ``fe_max_steps`` cannot reach (ws5 4-operand product, F5 nested product of
#      composites). (ws4 was hypothesised here as "too faint under 0.40*g" but DIRECT MI
#      measurement disproved it -- b~U(0,1) makes a^2/b heavy-tailed and dominant, MI=0.60;
#      ws4 is actually a class-3 divisor/operand residual-gain cell, formerly an xfail.)
#      A richer FE topology (multi-operand interaction search /
#      more steps / more rows) -- NOT a default unary re-tune -- is the only lever, so
#      these stay xfail-with-reason, not green-by-relaxation.
#
# Each non-pass cell below carries its class + the verified reason. Class (1) cells now PASS (the fix); classes (2)/(3)/(4) are xfailed with their specific cause
# so the suite is honest about WHY each is expected, never padded green.
# Documented non-pass cells: (formula, n) -> verified reason. Empty on purpose. The residual rescue (``fe_residual_rescue_enable``) judges columns on held-out predictive error: it admits the terms
# the rank-MI greedy cannot see (pair tables of the residual, weak real operands) and, under ``redundancy_policy='drop'``, prunes the columns that carry nothing the rest of the selection lacks
# (engineered columns and unattached raws by the held-out free-form residual; raw operands of an engineered column unless they improve a LINEAR model out of sample). The earlier xfails were
# spec mistakes (a weak REAL term called noise; a keep that excluded the operands of the single fused compound the framework builds on purpose; a product of composites expected to split) or
# gaps this stage closes. A new non-pass cell fails loudly unless it is documented here with its measured cause.
EXPECTED_XFAILS: dict = {}


def _maybe_xfail(formula, n, failures):
    """If this (formula, n) cell is a documented-expected non-pass (class 2/3/4), xfail it with the VERIFIED root cause instead of a bare failure. Class (1) bug cells
    are absent from the registry and so fail loudly until the fix holds."""
    reason = EXPECTED_XFAILS.get((formula, n))
    if reason is not None:
        pytest.xfail(f"{formula} n={n}: {reason}; observed fails={len(failures)}")


# ---------------------------------------------------------------------------
# Broad-coverage parametrization: every formula once at BROAD_N.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("NUMBA_DISABLE_JIT") == "1",
    reason=(
        "Cost, not correctness: a local NUMBA_DISABLE_JIT=1 run of MS_ratio_n_floor at BROAD_N=25000 was still "
        "running at the 2-HOUR mark, stuck in _mdlp_permutation_batch_njit -> _mdlp_best_split_njit -> "
        "_entropy_from_counts_njit (profiled: 931 split calls per feature against ~30 for the plain recursion, "
        "1.7M interpreted entropy calls, 97% of wall). One parametrisation alone would consume most of the "
        "nightly job's 340-minute budget, and there are 39 tests in this file. Nothing is lost: the nightly "
        "exists to make @njit BODIES visible to coverage.py, and those same MDLP/entropy kernels are exercised "
        "directly and cheaply by 26 other test files (test_mdlp_validated_split_fast covers the permutation-null "
        "path itself). What this test uniquely asserts -- that the SELECTOR picks the right features -- is a "
        "statistical claim about mlframe, not about numba, and the JIT-enabled CI run makes it on every push."
    ),
)
@pytest.mark.timeout(FIT_TIMEOUT)
@pytest.mark.parametrize("formula", sorted(FORMULAS.keys()))
def test_create_keep_drop_broad(formula):
    """Create keep drop broad."""
    _checkpoint(f"BROAD start {formula} n={BROAD_N}")
    spec = FORMULAS[formula]
    fe_steps = spec.get("fe_max_steps", 1)
    spec, selected, failures = _fit_and_eval(formula, BROAD_N, fe_max_steps=fe_steps)
    _checkpoint(f"BROAD done  {formula} n={BROAD_N} sel={selected} fails={len(failures)}")
    if failures:
        _maybe_xfail(formula, BROAD_N, failures)
        msg = "; ".join(f"[{f['kind']}] expected {f['expected']}" for f in failures)
        # The note (unavailable op) is surfaced so the verdict can separate "default-preset can't build this" from genuine selector misses.
        note = spec.get("needs_unavailable_op")
        if note:
            msg += f"  (NOTE: ground truth needs {note})"
        pytest.fail(f"{formula} n={BROAD_N}: {msg}  selected={selected}", pytrace=False)


# ---------------------------------------------------------------------------
# n-sweep for 2-3 representative formulas (one per difficulty axis we can afford):
#   ws1_easy_ratio_sqr        -- single weak ratio, weak-scaled family
#   F2_easy_two_pairs...      -- two genuine pairs w/ marginal-zero guard
#   MS_three_tier_strength    -- explicit n-dependent strong/mid/weak tiers
# NEVER n=100000 (OOMs on the 8GB box).
# ---------------------------------------------------------------------------
_NSWEEP_FORMULAS = ["ws1_easy_ratio_sqr", "F2_easy_two_pairs_marginal_zero_guard", "MS_three_tier_strength"]
_NSWEEP_NS = [1000, 5000, 20000, 50000]


@pytest.mark.timeout(NSWEEP_FIT_TIMEOUT)
@pytest.mark.parametrize("formula", _NSWEEP_FORMULAS)
@pytest.mark.parametrize("n", _NSWEEP_NS)
def test_create_keep_drop_nsweep(formula, n):
    """Create keep drop nsweep."""
    _checkpoint(f"NSWEEP start {formula} n={n}")
    spec = FORMULAS[formula]
    fe_steps = spec.get("fe_max_steps", 1)
    spec, selected, failures = _fit_and_eval(formula, n, fe_max_steps=fe_steps)
    _checkpoint(f"NSWEEP done  {formula} n={n} sel={selected} fails={len(failures)}")
    if failures:
        _maybe_xfail(formula, n, failures)
        msg = "; ".join(f"[{f['kind']}] expected {f['expected']}" for f in failures)
        note = spec.get("needs_unavailable_op")
        if note:
            msg += f"  (NOTE: ground truth needs {note})"
        pytest.fail(f"{formula} n={n}: {msg}  selected={selected}", pytrace=False)


@pytest.fixture(scope="session", autouse=True)
def _dump_ledger():
    """At session teardown, dump the full create/keep/drop ledger so the harness has the complete pass/fail data even when pytest exits non-zero."""
    yield
    ledger_path = _artifact_path("ckd_suite_ledger.json")
    try:
        import orjson

        payload = orjson.dumps(_LEDGER, option=orjson.OPT_INDENT_2)
        with open(ledger_path, "wb") as fh:
            fh.write(payload)
    except Exception as exc:
        try:
            import json
            import warnings

            warnings.warn(f"ckd ledger orjson dump failed ({exc!r}); using json fallback", stacklevel=2)
            with open(ledger_path, "w", encoding="utf-8") as fh:
                json.dump(_LEDGER, fh, indent=2)
        except Exception as exc2:
            import warnings

            warnings.warn(f"ckd ledger dump failed entirely: {exc2!r}", stacklevel=2)
