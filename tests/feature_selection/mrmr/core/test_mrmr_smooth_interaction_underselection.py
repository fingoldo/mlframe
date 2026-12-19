"""Regression: empty-raw-screen fallback must not be suppressed by a DROPPED engineered feature.

When the greedy screen returns 0 surviving raw features, MRMR rescues the raw feature(s) clearing the relevance floor, deduping them against the SURVIVING
engineered features (so a raw fully captured by a composite that DID reach the output is not re-injected). The dedup must condition only on engineered features
that ACTUALLY survive to output (``_engineered_recipes_``), NOT on every greedily-selected engineered name (``_engineered_features_``) -- the latter still
includes composites that were selected but then DROPPED (recipeless nested parents, or ones that failed the MI-prevalence gate).

The s319 failure (``y = 1.5*a*b + 0.5*g/k``, uniform, n=25000): the interaction composite ``mul(a,b)`` was formed but prevalence-gated out of the output, yet it
still suppressed raw ``b`` in the fallback dedup -- so the rescue collapsed to a single raw ``a`` and the FE space (HGB R^2 0.245) fell far below the all-raw
baseline (0.556), delta -0.311 < the -0.05 I5 bar. PRE-FIX support = {a}; POST-FIX support = {a,b,g,k} (delta +0.0005).

This drives a real MRMR fit on the generator's smooth-interaction case (the bug lives in the post-greedy fallback, so it needs the full fit) and asserts the
support is not collapsed to a single raw and retains the interaction operand ``b``.
"""

from __future__ import annotations

import os
import sys

import pytest

pytest.importorskip("pandas")

# NUMBA_DISABLE_CUDA is intentionally NOT force-set here (a restore-after-module fixture used to set-then-restore it alongside the other two vars below). numba
# reads NUMBA_DISABLE_CUDA once into an internal config cache the first time anything touches numba.cuda.is_available() in the process and never re-checks the
# live env var afterward -- a later-restore fixture puts the env var back correctly but cannot undo numba's own cache, which stays poisoned for the rest of this
# pytest-xdist worker regardless (see the identical bug, and this exact fix, in tests/feature_selection/fe/adaptive/test_fe_rung_schedule.py).
# CUDA_VISIBLE_DEVICES does not have this problem -- mlframe's own gpu_globally_disabled() re-reads it live via os.environ.get() on every call, with no caching --
# so it alone is sufficient to force this fit onto CPU; CI runners also have no GPU anyway.
_PRIOR_CUDA_ENV: dict = {}  # filled by the module fixture: a module-level override would run at collection and leak into earlier tests


@pytest.fixture(scope="module", autouse=True)
def _restore_cuda_env_after_module():
    """Undo this module's CUDA-disable env overrides once its own tests finish -- an unrestored module-level setdefault poisons every later test in the same
    pytest-xdist worker (see the identical bug fixed in test_biz_val_hybrid_cooccur_clusterrep.py, which caused a ~13-test GPU-dispatch failure cluster in a
    completely different worker)."""
    _PRIOR_CUDA_ENV.update({k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "MLFRAME_DISABLE_HNSW")})
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("MLFRAME_DISABLE_HNSW", "1")
    yield
    for _k, _v in _PRIOR_CUDA_ENV.items():
        if _v is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _v


_TD = os.path.dirname(os.path.abspath(__file__))
if _TD not in sys.path:
    sys.path.insert(0, _TD)
from tests.feature_selection._mrmr_realistic_data import make_realistic_case

from mlframe.feature_selection.filters.mrmr import MRMR


@pytest.mark.timeout(1800)
def test_smooth_interaction_fallback_not_suppressed_by_dropped_composite():
    """s319: the bilinear ``a*b`` operands must survive the empty-raw fallback even when the
    ``mul(a,b)`` composite that captures them is dropped from the output."""
    df, y, _meta = make_realistic_case(
        seed=319,
        n=25000,
        distribution="uniform",
        target_family="smooth_interaction",
        task="regression",
    )
    fs = MRMR(
        verbose=0,
        random_seed=319,
        fe_max_steps=2,
        fe_auto_escalation_enable=True,
        dcd_enable=False,
        build_friend_graph=False,
        cluster_aggregate_enable=False,
    ).fit(df, y)
    support = set(fs.get_feature_names_out())
    # CONTRACT (re-framed 2026-06-23): this test's TRUE contract is the I5 NO-HARM biz-value bar named in the docstring (FE HGB R^2 must not fall below the all-raw
    # baseline by more than 0.05), and that the bilinear interaction is not LOST (the pre-fix bug collapsed the support to a single operand {a}, dropping the a*b
    # product the model needs -> R^2 0.245 vs 0.556). The original assertions pinned a specific *means* -- ``b`` as a RAW survivor and >=3 raws -- which became stale
    # when FE legitimately evolved (commit 5301778c "collapse FE fragmentation to ONE clean compound") to capture the interaction INSIDE one nested compound (e.g.
    # ``add(cbrt(g),exp(mul(a,abs(b))))`` + raw ``k``):
    # measured FE R^2 0.5652 vs raw 0.5642 (delta +0.001, well inside the -0.05 bar). Re-frame to the real contract so the better compound representation passes while
    # the under-selection collapse still fails (per the project rule: re-frame outdated tests to the better behaviour, do not revert the win).
    # (1) The interaction operands a AND b must BOTH be captured -- as raw survivors OR referenced inside a
    #     surviving engineered feature (not collapsed to a single operand as in the pre-fix bug).
    from mlframe.feature_selection.filters._confirm_predictor_engineered import _PARENT_TOKEN_SPLIT
    from mlframe.feature_selection.filters._mrmr_fit_impl._finalise import raw_operands_of_token

    _raw = set(map(str, df.columns))

    def _tokens(_nm):
        """The raw columns a selected name is built from. A pair column ``(a__mul__b)`` names both operands; a word regex read it as one unknown token."""
        return {r for _t in _PARENT_TOKEN_SPLIT.split(str(_nm)) for r in raw_operands_of_token(_t, _raw)}

    captured = set().union(*(_tokens(nm) for nm in support)) if support else set()
    assert {"a", "b"} <= captured, (
        f"interaction operands a,b not both captured (raw or within a compound) -> under-selection "
        f"collapsed the support to {sorted(support)}; the bilinear a*b product is lost."
    )
    # (2) I5 NO-HARM: FE feature space must not be worse than all-raw by more than the 0.05 bar.
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import cross_val_score

    X_fe = fs.transform(df)
    r2_fe = cross_val_score(HistGradientBoostingRegressor(random_state=0), X_fe, y, cv=3, scoring="r2").mean()
    r2_raw = cross_val_score(HistGradientBoostingRegressor(random_state=0), df.to_numpy(), y, cv=3, scoring="r2").mean()
    assert r2_fe >= r2_raw - 0.05, (
        f"FE under-selection HARMS biz-value: FE R^2={r2_fe:.4f} vs raw R^2={r2_raw:.4f} "
        f"(delta {r2_fe - r2_raw:+.4f} < the -0.05 I5 bar); support={sorted(support)}"
    )
