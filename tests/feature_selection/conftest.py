"""
Shared fixtures for feature_selection tests. Used by both test_wrappers.py and test_filters.py
"""

import os
import sys

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

_MRMR_MOD_NAME = "mlframe.feature_selection.filters.mrmr"


def _cuda_available_for_tests() -> bool:
    """Cuda available for tests."""
    try:
        from mlframe.feature_selection.filters._fe_gpu_strict import _cuda_usable

        return bool(_cuda_usable())
    except Exception:
        return False


# CPU path always; add the GPU-resident STRICT path only when a CUDA device is usable (CPU-only hosts run one param).
_STRICT_MODES = ["0"] + (["1"] if _cuda_available_for_tests() else [])


@pytest.fixture(params=_STRICT_MODES, ids=lambda m: f"strict={m}")
def strict_mode(request, monkeypatch):
    """Parametrize an MRMR selection / biz_value test over BOTH FE backends: the exact CPU path (``MLFRAME_FE_GPU_STRICT=0``) and -- when a GPU is present -- the
    STRICT GPU-resident path (``=1``). Request this fixture from any test whose assertion is a selection / feature-recovery contract that must hold on both paths,
    so a GPU regression can never pass by only exercising the CPU side. On a CPU-only host it collapses to the single CPU param. Returns the mode string (rarely
    needed; the env is already set)."""
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", request.param)
    return request.param


@pytest.fixture(autouse=True)
def _clear_mrmr_fit_cache_between_tests():
    """Reset the process-wide ``MRMR._FIT_CACHE`` before each test so the order-dependent cache state doesn't leak across the suite.

    Pre-fix (batch-2 random-ordering run): cache entries from earlier tests survived into
    ``test_mrmr_cache_does_not_collide_on_distinct_targets_with_shared_samples`` (which probes negative collision semantics) and
    ``test_fix2_pandas_target_columns_cleaned_after_fit_exception`` (which checks post-fit state), causing both to fail intermittently under ``pytest-randomly``
    ordering. Both pass in isolation. The cache is a class attribute on MRMR, so a fresh one is needed at every test boundary.

    Public ``MRMR.clear_fit_cache()`` is already documented as the suite-boundary drain hook (mrmr.py:511-519); we reuse it here so test isolation matches the
    production-mediated reset path exactly.

    Fast-path: ~54 / 118 files under tests/feature_selection/ never touch MRMR, so the autouse import would force the ~hundreds-of-ms numba+sklearn subgraph
    eagerly. Probe ``sys.modules`` first; if the mrmr module is not yet loaded, no test in scope has triggered a fit and the cache is guaranteed empty -- skip the
    import entirely.
    """
    _mrmr_mod = sys.modules.get(_MRMR_MOD_NAME)
    if _mrmr_mod is None:
        yield
        return
    try:
        _mrmr_mod.MRMR.clear_fit_cache()
        # Module-level cross-target identity cache must also drain: a prior test storing an "identity" fingerprint can short-circuit fit() in a later test via
        # _fit_identity_shortcut, bypassing the target-column injection and cleanup -- the order-dependent flake in
        # test_fix2_pandas_target_columns_cleaned_after_fit_exception under random ordering.
        with getattr(_mrmr_mod, "_MRMR_IDENTITY_FP_LOCK", _NullCtx()):
            _mrmr_mod._MRMR_IDENTITY_FP_CACHE.clear()
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        # If clearing fails (e.g. coverage-active subprocess that skips heavy fixtures), don't block the test from running its own setup.
        pass
    yield


@pytest.fixture(autouse=True)
def _reset_fe_module_memos_between_tests():
    """Empty the process-wide memos of the device FE helpers before each test, so a design, residual, stacked external matrix, stratum layout or link probe of one test never answers another.

    Each memo is a pure function of its key, so this only costs a rebuild; most compiled-kernel registries are not reset (recompiling them every test would dominate the suite);
    the kernel memos listed here rebuild from cupy's in-process compile cache, so clearing them costs only the wrapper.
    """
    for mod_name, resets in (
        ("mlframe.feature_selection.filters._unary_credit_design_gpu", ("_RESIDUAL_MEMO", "_DESIGN_PENDING", "_DESIGN_MEMO")),
        ("mlframe.feature_selection.filters._gpu_resident_extval", ("_EXT_COLUMNS",)),
        ("mlframe.feature_selection.filters._fe_batched_mi", ("_LABEL_CASTS",)),
        ("mlframe.feature_selection.filters._cmi_null_strata_gpu", ("_GATHER_U8",)),
        ("mlframe.feature_selection.filters._device_blocks", ("_GATHER_PTRS",)),
        ("mlframe.feature_selection.filters._device_sort_safe", ("_PACK_FLAG",)),
        ("mlframe.feature_selection.filters._fe_cmi_perm_null_gpu", ("_FLOOR_MEAN_MODULES",)),
        ("mlframe.feature_selection.filters._qbin_codes_fused_gpu", ("_MODULES", "_SEARCH")),
        ("mlframe.feature_selection.filters._family_maxt_gate_device", ("_PX_STATS",)),
        ("mlframe.feature_selection.filters._column_bounds_gpu", ("_MODULES", "_SM_COUNT")),
        ("mlframe.feature_selection.filters._zeroed_workspace", ("_BUFFERS",)),
        ("mlframe.feature_selection.filters._dense_rank_levels_gpu", ("_STATES",)),
        ("mlframe.feature_selection.filters._cell_moments_kernel", ("_FOLD_ONCE",)),
        ("mlframe.feature_selection.filters._code_range_gpu", ("_MODULES",)),
        ("mlframe.feature_selection.filters._pair_mi_perm_cuda_bin", ("_KERNELS_WARP",)),
        ("mlframe.feature_selection.filters._batch_pair_mi_cuda_fm", ("_FM_V2_KERNELS",)),
        ("mlframe.feature_selection.filters._permutation_null_joint_kernel", ("_KERNELS_V2",)),
        ("mlframe.feature_selection.filters._cmi_null_strata_wide_gpu", ("_LONG_CACHE",)),
        ("mlframe.feature_selection.filters._fe_plan._machines", ("_LINK",)),
        ("mlframe.feature_selection.filters._gain_stats_codes_gpu", ("_CODES_MEMO",)),
        ("mlframe.feature_selection.filters._feature_engineering_pairs._pairs_sufficiency_gpu", ("_SHARED",)),
        ("mlframe.feature_selection.filters._batch_mi_noise_gate_bits", ("_GATE_MEMO",)),
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for name in resets:
            memo = getattr(mod, name)
            if name == "_DESIGN_PENDING":
                for event in list(memo.values()):
                    event.set()  # a call still waiting for a build is woken, not left behind
            memo.clear()
    yield


class _NullCtx:
    """Groups tests covering NullCtx."""
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


#: The ``fe_*_enable`` families that were OFF by default before MRMR's defaults became "every family except the GBM seeder and the alternate scorers".
#: Tests written against the old defaults (default-off byte identity, "enabling X adds columns", the lightest-config preset) pin them off through this dict.
LEGACY_FE_OFF = {
    "fe_hybrid_orth_auto_scorer_enable": False,
    "fe_hybrid_orth_three_gate_enable": False,
    "fe_hybrid_orth_meta_enable": False,
    "fe_hybrid_orth_cmim_enable": False,
    "fe_hybrid_orth_ensemble_enable": False,
    "fe_hybrid_orth_ksg_enable": False,
    "fe_hybrid_orth_bootstrap_enable": False,
    "fe_hybrid_orth_jmim_enable": False,
    "fe_hybrid_orth_tc_enable": False,
    "fe_hybrid_orth_copula_enable": False,
    "fe_hybrid_orth_hsic_enable": False,
    "fe_hybrid_orth_dcor_enable": False,
    "fe_hybrid_orth_lasso_enable": False,
    "fe_hybrid_orth_elasticnet_enable": False,
    "fe_cat_num_interaction_enable": False,
    "fe_cat_pair_enable": False,
    "fe_cat_triple_enable": False,
    "fe_composite_group_agg_enable": False,
    "fe_conditional_quantile_rank_enable": False,
    "fe_conditional_residual_enable": False,
    "fe_count_encoding_enable": False,
    "fe_escalation_feedforward_enable": False,
    "fe_escalation_underdelivery_enable": False,
    "fe_frequency_encoding_enable": False,
    "fe_gate_med_enable": False,
    "fe_gradient_interaction_enable": False,
    "fe_group_distance_enable": False,
    "fe_grouped_agg_enable": False,
    "fe_grouped_delta_enable": False,
    "fe_grouped_quantile_enable": False,
    "fe_hybrid_orth_adaptive_arity_enable": False,
    "fe_hybrid_orth_adaptive_degree_enable": False,
    "fe_hybrid_orth_cluster_basis_enable": False,
    "fe_hybrid_orth_conditional_routing_enable": False,
    "fe_hybrid_orth_diff_basis_enable": False,
    "fe_ii_routing_enable": False,
    "fe_lagged_diff_enable": False,
    "fe_lof_enable": False,
    "fe_mahalanobis_density_enable": False,
    "fe_mi_greedy_cmi_enable": False,
    "fe_mi_greedy_enable": False,
    "fe_missingness_count_enable": False,
    "fe_missingness_indicator_enable": False,
    "fe_missingness_pattern_enable": False,
    "fe_numeric_decompose_enable": False,
    "fe_ordinal_pattern_enable": False,
    "fe_pair_perm_null_admission_enable": False,
    "fe_pair_prewarp_enable": False,
    "fe_pairwise_log_ratio_enable": False,
    "fe_pairwise_ratio_enable": False,
    "fe_random_fourier_enable": False,
    "fe_rankgauss_enable": False,
    "fe_rare_category_enable": False,
    "fe_semi_supervised_enable": False,
    "fe_sir_direction_enable": False,
    "fe_stability_vote_enable": False,
    "fe_temporal_agg_enable": False,
}


def legacy_mrmr(**overrides):
    """``MRMR(**overrides)`` with the families that used to be off by default switched off; an explicit override wins."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    return MRMR(**{**LEGACY_FE_OFF, **overrides})


def make_fast_mrmr(*, fe: bool = False, dcd: bool = False, **overrides):
    """Construct a fast, fully-deterministic ``MRMR`` for the biz_value layer suite.

    The base preset is the lightest configuration shared across the layer files:
    no feature engineering, no DCD/cluster-aggregate, no friend-graph, no cat-FE, 10-bin quantization, fixed seed. ``fe=True`` / ``dcd=True`` flip those two axes
    on; any other constructor kwarg can be overridden via ``**overrides``.

    MRMR is imported lazily inside the factory so importing this conftest does not eagerly pull the heavy numba+sklearn MRMR subgraph (the import-cost avoidance
    relied upon by the ``_clear_mrmr_fit_cache_between_tests`` fast-path above)."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    kwargs = dict(
        **LEGACY_FE_OFF,
        verbose=0,
        interactions_max_order=1,
        fe_max_steps=0,
        dcd_enable=False,
        cluster_aggregate_enable=False,
        build_friend_graph=False,
        cat_fe_config=None,
        quantization_nbins=10,
        random_seed=0,
        # Honour this factory's "lightest config" contract: the default-ON hinge/change-point basis (an FE stage independent of fe_max_steps) detects a slope change in a
        # signal column and appends ``X__relu_*`` legs, which are legitimate FE but pollute the SELECTION / default-off invariants the biz_value layers pin (a signal's
        # relu derivative outranking the raw column, or appearing under a "scorer off" assertion). Hinge behaviour is tested directly in its own files; pin it off here.
        # An explicit override (or fe=True) re-enables it.
        fe_hinge_enable=False,
        # Same "lightest config" contract for the directed discrete-structural FE families (modular / pairwise-modular / integer-lattice / row-argmax / conditional-gate):
        # each is an FE stage independent of fe_max_steps and default-ON, so they inject engineered columns into the supposed no-FE baseline -- a gate_/argmax_/pmod_
        # column outranking the raw set or dragging a LINEAR downstream score below the raw-only level (MI-relevant but not linearly usable). The biz_value layers measure
        # the raw screen / hybrid-orth delta against a TRULY raw-only baseline, so pin these off here. An explicit override re-enables them.
        fe_modular_enable=False,
        fe_pairwise_modular_enable=False,
        fe_integer_lattice_enable=False,
        fe_row_argmax_enable=False,
        fe_conditional_gate_enable=False,
        # Same "lightest config" contract for the hybrid-orth triplet/quadruplet cross-basis FE: both are default-ON ctor params (independent of fe_max_steps), and a
        # ``a*b*c__He1_He1_He1`` composite column can outrank a weaker-MI raw/derived column (e.g. a missingness indicator) under the tiny max_features budgets these
        # biz_value layers use, breaking the "no-FE baseline" contract. Pin off here; an explicit override re-enables.
        fe_hybrid_orth_triplet_enable=False,
        fe_hybrid_orth_quadruplet_enable=False,
    )
    if fe:
        kwargs["fe_max_steps"] = 1
        kwargs["fe_hinge_enable"] = True
        kwargs["fe_modular_enable"] = True
        kwargs["fe_pairwise_modular_enable"] = True
        kwargs["fe_integer_lattice_enable"] = True
        kwargs["fe_row_argmax_enable"] = True
        kwargs["fe_conditional_gate_enable"] = True
        kwargs["fe_hybrid_orth_triplet_enable"] = True
        kwargs["fe_hybrid_orth_quadruplet_enable"] = True
    if dcd:
        kwargs["dcd_enable"] = True
    kwargs.update(overrides)
    # Every FE family is suppressed by this preset's ``fe_max_steps=0`` ("no FE at all"), which is unconditional by design. A caller that explicitly switches a family
    # ON wants that stage to RUN, so give it the minimum budget -- otherwise the fit is silently raw-only and every assertion about engineered columns degenerates to
    # "the roster is empty", which passes for the wrong reason or fails confusingly. Matches any ``fe_*_enable`` (including sub-features like
    # ``fe_hybrid_orth_ksg_enable``, which turn on a leg of a family without naming the family itself). Only a TRUTHY explicit opt-in counts: passing a flag as False
    # is how callers pin a family off, and must not hand out a budget. An explicit fe_max_steps wins.
    if "fe_max_steps" not in overrides and any(k.startswith("fe_") and k.endswith("_enable") and v for k, v in overrides.items()):
        kwargs["fe_max_steps"] = 1
    return MRMR(**kwargs)


# Re-export the canonical fast-mode flag and helper from the root conftest. Subdir tests historically imported ``IS_FAST_MODE`` from this conftest; preserve that name
# but make the import-time snapshot a thin re-export of the live root value. ``is_fast_mode()`` is the authoritative live check used inside the collection hook below;
# the constant captures the value at import time for callers that only need a parametrize-decorator-time snapshot.
from tests.conftest import IS_FAST_MODE, is_fast_mode


def _coverage_active() -> bool:
    """True iff coverage.py is currently tracing this process. Used to skip tests that spawn threads via joblib.Parallel / multiprocessing.dummy -- those interact
    badly with coverage's sys.settrace on Windows (RuntimeError: can't start new thread + AttributeError: 'DummyProcess' has no 'terminate') and break the coverage
    run. Tests still pass in standard pytest invocations; only the coverage-measurement path skips them.

    B2#40 note: this probe ALWAYS returns False in the default suite invocation because ``addopts = "--no-cov"`` in pyproject globally disables coverage. The probe
    is intentionally retained because the NIGHTLY numba-coverage workflow (``.github/workflows/numba-coverage.yml``) explicitly enables coverage via ``--cov`` after
    force-disabling numba JIT, and in THAT path the joblib + DummyProcess interactions surface. Callers in this conftest gate joblib-Parallel tests behind
    ``COVERAGE_ACTIVE`` so the coverage run stays green.
    """
    try:
        import coverage as _cov

        return _cov.Coverage.current() is not None
    except Exception:
        return False


COVERAGE_ACTIVE = _coverage_active()


# NOTE: a richer ``fast_subset`` lives in tests/conftest.py (top-level). This local copy preserves the historical ``n=`` kwarg used by callers in
# ``feature_selection``. Both share the same MLFRAME_FAST env-var gate via the live ``is_fast_mode()`` check (not the import-time snapshot, so a mid-session env
# mutation is observed correctly).
def fast_subset(seq, n: int = 1):
    """Fast subset."""
    items = list(seq)
    if is_fast_mode() and len(items) > n:
        return items[:n]
    return items


# Marker for tests that are too slow to run under fast mode (e.g. multi-thousand-row benches, multi-seed h2h vs sklearn). Test bodies stay
# untouched; the collection hook below skips them when MLFRAME_FAST=1.
def _register_slow_marker(config):
    """Register slow marker."""
    config.addinivalue_line(
        "markers",
        "slow: skip when MLFRAME_FAST=1 (heavy bench / multi-seed / etc.)",
    )


# Register `no_xdist` marker. The marker alone is a no-op without the collection hook below; tests that rely on stable file-system state (golden tests wiping
# numba __pycache__) must skip when pytest-xdist parallelism is active so workers don't compete for the same cache directory.
def pytest_configure(config):
    """Pytest configure."""
    config.addinivalue_line(
        "markers",
        "no_xdist: skip when pytest-xdist is collecting workers in parallel",
    )
    _register_slow_marker(config)


def pytest_collection_modifyitems(config, items):
    """Pytest collection modifyitems."""
    skip_xdist = pytest.mark.skip(reason="requires sequential execution (numba cache lock)")
    skip_slow = pytest.mark.skip(reason="MLFRAME_FAST=1 set; slow-marked test skipped for fast iteration")
    dist = getattr(config.option, "dist", "no")
    # ``is_fast_mode()`` is live (re-reads MLFRAME_FAST) and reflects ``--fast`` set by the root conftest's ``pytest_configure`` even when this hook runs before the snapshot updates.
    fast = is_fast_mode()
    for item in items:
        if dist != "no" and "no_xdist" in item.keywords:
            item.add_marker(skip_xdist)
        if fast and "slow" in item.keywords:
            item.add_marker(skip_slow)


# ================================================================================================
# Common Classification Fixtures
# ================================================================================================


@pytest.fixture
def simple_classification_data():
    """Generate simple classification data with known informative features. Delegates to the centralized ``make_informative_noise_classification`` builder in ``tests/training/synthetic.py`` so seed handling + feature naming match the project-wide convention."""
    from tests.training.synthetic import make_informative_noise_classification

    return make_informative_noise_classification(n_samples=200, n_informative=5, n_noise=15, seed=42)


@pytest.fixture
def simple_regression_data():
    """Generate simple regression data with known informative features. Local RNG (no global mutation)."""
    rng = np.random.default_rng(42)
    n_samples = 200
    n_informative = 5
    n_noise = 15

    X_informative = rng.standard_normal(size=(n_samples, n_informative))
    y = 3 * X_informative[:, 0] + 2 * X_informative[:, 1] - X_informative[:, 2] + 0.5 * X_informative[:, 3] + rng.standard_normal(n_samples) * 0.1

    X_noise = rng.standard_normal(size=(n_samples, n_noise))
    X = np.hstack([X_informative, X_noise])

    feature_names = [f"informative_{i}" for i in range(n_informative)] + [f"noise_{i}" for i in range(n_noise)]

    X_df = pd.DataFrame(X, columns=feature_names)

    return X_df, y, list(range(n_informative))


@pytest.fixture
def imbalanced_classification_data():
    """Generate imbalanced classification data (95/5 split). Local RNG (no global mutation)."""
    rng = np.random.default_rng(42)
    n_samples = 400
    n_informative = 5
    n_noise = 15

    X_informative = rng.standard_normal(size=(n_samples, n_informative))

    scores = X_informative[:, 0] + X_informative[:, 1] - X_informative[:, 2]
    threshold = np.percentile(scores, 95)
    y = (scores > threshold).astype(int)

    X_noise = rng.standard_normal(size=(n_samples, n_noise))
    X = np.hstack([X_informative, X_noise])

    feature_names = [f"informative_{i}" for i in range(n_informative)] + [f"noise_{i}" for i in range(n_noise)]

    X_df = pd.DataFrame(X, columns=feature_names)

    return X_df, y, list(range(n_informative))


@pytest.fixture
def multiclass_data():
    """Generate multiclass classification data."""
    X, y = make_classification(n_samples=300, n_features=20, n_informative=5, n_redundant=0, n_classes=5, n_clusters_per_class=1, random_state=42)
    feature_names = [f"feature_{i}" for i in range(20)]
    X_df = pd.DataFrame(X, columns=feature_names)

    return X_df, y, list(range(5))


@pytest.fixture
def high_dimensional_data():
    """Generate high-dimensional data (p > n). Local RNG (no global mutation). Kept inline rather than migrated to ``make_informative_noise_classification`` because the legacy signal uses x0+x1 only (n_informative=2 score) while reporting informative_indices=range(3); the centralized builder couples score-arity to n_informative, so a drop-in migration would silently change y for existing consumers."""
    rng = np.random.default_rng(42)
    n_samples = 50
    n_informative = 3
    n_noise = 100

    X_informative = rng.standard_normal(size=(n_samples, n_informative))
    y = (X_informative[:, 0] + X_informative[:, 1] > 0).astype(int)

    X_noise = rng.standard_normal(size=(n_samples, n_noise))
    X = np.hstack([X_informative, X_noise])

    feature_names = [f"informative_{i}" for i in range(n_informative)] + [f"noise_{i}" for i in range(n_noise)]

    X_df = pd.DataFrame(X, columns=feature_names)

    return X_df, y, list(range(n_informative))


@pytest.fixture
def correlated_features_data():
    """Generate data with correlated informative features. Local RNG (no global mutation)."""
    rng = np.random.default_rng(42)
    n_samples = 200

    base1 = rng.standard_normal(n_samples)
    base2 = rng.standard_normal(n_samples)

    X_informative = np.column_stack([base1, base1 + rng.standard_normal(n_samples) * 0.1, base2, base2 + rng.standard_normal(n_samples) * 0.1, base1 + base2])

    y = (base1 + base2 > 0).astype(int)

    X_noise = rng.standard_normal(size=(n_samples, 15))
    X = np.hstack([X_informative, X_noise])

    feature_names = [f"informative_{i}" for i in range(5)] + [f"noise_{i}" for i in range(15)]

    X_df = pd.DataFrame(X, columns=feature_names)

    return X_df, y, list(range(5))


# ================================================================================================
# MRMR-Specific Fixtures
# ================================================================================================


@pytest.fixture
def synergistic_features_data():
    """
    Generate data with synergistic feature relationships.
    y = a^2/b + log(c)*sin(d)
    MRMR should detect all 4 features and recommend engineered features.
    """
    rng = np.random.default_rng(42)
    n = 10_000  # Smaller for faster tests

    a = rng.random(n) + 0.1  # Avoid zero
    b = rng.random(n) + 0.1
    c = rng.random(n) + 0.1
    d = rng.random(n) * 2 * np.pi
    e = rng.random(n)  # Noise feature

    y = a**2 / b + np.log(c) * np.sin(d)

    df = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "e": e,
        }
    )

    return df, y, ["a", "b", "c", "d"]


@pytest.fixture
def multiplicative_synergy_data():
    """Data where y = a * b + noise, testing multiplicative synergy detection."""
    rng = np.random.default_rng(42)
    n = 5_000

    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)  # Noise

    y = a * b + rng.standard_normal(n) * 0.1

    df = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "c": c,
        }
    )

    return df, y, ["a", "b"]


@pytest.fixture
def additive_synergy_data():
    """Data where y = a + b + noise, testing additive relationship."""
    rng = np.random.default_rng(42)
    n = 5_000

    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)  # Noise

    y = a + b + rng.standard_normal(n) * 0.1

    df = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "c": c,
        }
    )

    return df, y, ["a", "b"]


@pytest.fixture
def nonlinear_transform_data():
    """Data with nonlinear transforms: y = sin(a) + log(b+1) + c^2"""
    rng = np.random.default_rng(42)
    n = 5_000

    a = rng.random(n) * 2 * np.pi
    b = rng.random(n)
    c = rng.standard_normal(n)
    d = rng.standard_normal(n)  # Noise

    y = np.sin(a) + np.log(b + 1) + c**2 + rng.standard_normal(n) * 0.1

    df = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "c": c,
            "d": d,
        }
    )

    return df, y, ["a", "b", "c"]


@pytest.fixture
def feature_engineering_example_data():
    """
    The user's exact example from the ticket:
    y = a^2/b + f/5 + log(c)*sin(d)

    Note: 'f' is not in DataFrame, so effectively y = a^2/b + log(c)*sin(d)
    MRMR should select a, b, c, d and recommend:
    - mul(log(c), sin(d))
    - mul(sqr(a), reciproc(b))
    """
    rng = np.random.default_rng(42)
    n = 10_000

    a = rng.random(n) + 0.1
    b = rng.random(n) + 0.1
    c = rng.random(n) + 0.1
    d = rng.random(n) * 2 * np.pi
    e = rng.random(n)  # Noise

    y = a**2 / b + np.log(c) * np.sin(d)

    df = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "e": e,
        }
    )

    return df, y, ["a", "b", "c", "d"]
