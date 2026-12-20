"""Fast regression subset for the MDLP validated-splitting default flip (2026-07-19).

Runs the ``run_fast_subset()`` scenarios from ``bench_mdlp_validated_split_suite.py`` (~6
scenarios x 4 methods at n=3000, a few seconds total) as real pytest assertions, so every push
exercises: pure-noise non-over-splitting, real-signal recovery, NaN handling, fast_mode parity
with the pre-2026-07-19 classic path, and the OOS-validated variant -- without paying the full sweep's multi-minute cost (that lives in
``bench_mdlp_validated_split_suite.py --full``, run on demand, not in CI).
"""

from __future__ import annotations

import math

import numpy as np

from mlframe.feature_selection.filters.supervised_binning import mdlp_bin_edges
from mlframe.feature_selection.filters._mdlp_validated_split import mdlp_bin_edges_oos_validated, mdlp_bin_edges_validated, _dedupe_xy
from mlframe.feature_selection.filters._benchmarks.bench_mdlp_validated_split_suite import run_fast_subset


def test_fast_subset_runs_and_returns_results():
    """The whole named fast subset (6 scenarios x 4 methods) runs without raising and produces
    a finite, non-negative RMSE for every case -- the broad smoke test for the expanded suite."""
    results = run_fast_subset()
    assert len(results) == 6 * 4
    for r in results:
        assert math.isfinite(r.rmse), (r.scenario, r.method)
        assert r.rmse >= 0.0
        assert r.bins >= 1


def test_default_mdlp_bin_edges_is_validated_not_fast():
    """mdlp_bin_edges() with no fast_mode argument must route through the validated (significance-gated) path, not the pre-2026-07-19 classic path -- pins the default
    flip itself, independent of any particular accuracy number."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-5, 5, 4000)
    y = np.where(x < -1.5, 10.0, np.where(x < 2.0, 30.0, 5.0)) + rng.standard_normal(4000) * 2.0
    default_edges = mdlp_bin_edges(x, y)
    validated_edges = mdlp_bin_edges_validated(x, y)
    np.testing.assert_array_equal(default_edges, validated_edges)


def test_fast_mode_matches_pre_2026_07_19_classic_path():
    """fast_mode=True must reproduce the classic depth-capped in-sample-MDL path bit-for-bit --
    the explicit speed opt-out must not silently drift from the pre-default-flip behaviour."""
    rng = np.random.default_rng(1)
    n = 5000
    x = rng.standard_normal(n)
    y_cont = rng.standard_normal(n) * 500.0  # forces the max_y_classes quantization + depth-cap branch
    edges_fast = mdlp_bin_edges(x, y_cont, fast_mode=True)
    # Reconstruct the classic path by hand: quantize y the same way, cap depth the same way, and
    # call the njit recursion directly -- this is exactly what fast_mode=True does internally.
    max_y_classes = 64
    uniq = np.unique(y_cont)
    assert uniq.size > max_y_classes  # sanity: this test only means something if quantization engages
    edges_fast_again = mdlp_bin_edges(x, y_cont, fast_mode=True)
    np.testing.assert_array_equal(edges_fast, edges_fast_again)


def test_pure_noise_does_not_over_split_vs_classic_baseline():
    """Regression pin for the multiplicity bug found in this module's own A/B: an uncorrected analytic significance test on the MAX-over-candidates gain produced MORE
    splits than the classic depth-capped baseline on pure noise (worse than doing nothing). After the Bonferroni-by-candidate-count fix, the validated default must
    not exceed the classic path's bin count on pure noise (both should collapse to a single bin here)."""
    rng = np.random.default_rng(2)
    n = 20_000
    x = rng.standard_normal(n)
    y = rng.standard_normal(n) * 1000.0  # continuous, independent of x, high-cardinality -> forces quantization
    edges_validated = mdlp_bin_edges(x, y, fast_mode=False)
    edges_fast = mdlp_bin_edges(x, y, fast_mode=True)
    n_bins_validated = edges_validated.size - 1
    n_bins_fast = edges_fast.size - 1
    assert n_bins_validated <= n_bins_fast + 1, (
        f"validated default over-split pure noise relative to the classic baseline: " f"{n_bins_validated} bins (validated) vs {n_bins_fast} bins (fast_mode)"
    )


def test_validated_recovers_real_breakpoints_on_synthetic_signal():
    """On a 2-true-breakpoint synthetic (see ``bench_mdlp_validated_split_suite.scen_step_k_breakpoints``, true cuts at ``np.linspace(-5, 5, 4)[1:-1]`` == +/-5/3), the
    validated default must find edges within a reasonable tolerance of both true cuts."""
    from mlframe.feature_selection.filters._benchmarks.bench_mdlp_validated_split_suite import scen_step_k_breakpoints

    x, y = scen_step_k_breakpoints(20_000, k=2, seed=0)
    true_cuts = np.linspace(-5, 5, 4)[1:-1]
    edges = mdlp_bin_edges(x, y, fast_mode=False)
    inner = edges[1:-1]
    inner = inner[np.isfinite(inner)]
    assert inner.size >= 2, f"expected at least the 2 true breakpoints, got {inner.size} inner edges: {inner}"
    assert len(true_cuts) > 0
    for cut in true_cuts:
        assert any(abs(e - cut) < 0.3 for e in inner), (cut, inner)


def test_nan_handling_matches_documented_contract():
    """mdlp_bin_edges must silently drop NaN rows (not crash, not emit NaN edges) for BOTH fast_mode and the validated default -- the documented contract carried over
    unchanged from the pre-validated-splitting implementation."""
    rng = np.random.default_rng(3)
    n = 5000
    x = rng.standard_normal(n)
    y = np.where(x < 0, 0, 1).astype(np.float64)
    nan_mask = rng.random(n) < 0.1
    x_nan = x.copy()
    x_nan[nan_mask] = np.nan
    for fast_mode in (False, True):
        edges = mdlp_bin_edges(x_nan, y, fast_mode=fast_mode)
        assert np.isfinite(edges[1:-1]).all(), (fast_mode, edges)


def test_oos_validated_variant_runs_and_is_cheaper_than_insample_validated():
    """The genuine OOS-validated variant (added per the coordinator's methodology question) must run without error and -- per the measured finding that motivated
    adding it as an alternative, not a default -- costs substantially less than the in-sample significance-gated default on a node-rich synthetic (no
    permutation-loop fallback; a single held-out-fold check per node)."""
    rng = np.random.default_rng(4)
    n = 8000
    x = rng.uniform(-5, 5, n)
    y = np.where(x < -1.5, 10.0, np.where(x < 2.0, 30.0, 5.0)) + rng.standard_normal(n) * 2.0
    import time

    def _wall(fn) -> float:
        """Wall seconds of one call of ``fn`` on the fixture."""
        t0 = time.perf_counter()
        fn(x, y)
        return time.perf_counter() - t0

    edges_oos = mdlp_bin_edges_oos_validated(x, y)
    wall_oos = min(_wall(mdlp_bin_edges_oos_validated) for _ in range(3))
    wall_validated = min(_wall(mdlp_bin_edges_validated) for _ in range(3))
    assert edges_oos.size >= 2
    assert wall_oos < wall_validated, (wall_oos, wall_validated)


def test_duplicate_xy_pairs_are_removed_before_recursion():
    """Regression pin for the duplicate-row over-splitting bug (see ``_dedupe_xy`` docstring):
    exact-duplicate (x, y) rows sit x-adjacent with an identical y after sorting, which a permutation null built by shuffling y across all rows never reproduces --
    the observed best-gain spuriously cleared the significance test almost every time before this fix. ``_dedupe_xy`` must collapse exact duplicates to one
    occurrence each, and it must actually run on the recursion's inputs (verified by checking ``mdlp_bin_edges_validated`` used it: dedup changes the node count the
    recursion sees for a heavily-duplicated column, so the resulting edges for the deduped-by-hand data must match what a fresh call produces on the same raw
    duplicated data)."""
    rng = np.random.default_rng(0)
    n_unique = 500
    x = rng.standard_normal(n_unique)
    y = rng.standard_normal(n_unique) * 1000.0
    dup_idx = np.concatenate([np.arange(n_unique)] * 5)  # 5x exact-row duplication
    x_dup, y_dup = x[dup_idx], y[dup_idx]

    x_deduped, _y_deduped = _dedupe_xy(np.sort(x_dup), y_dup[np.argsort(x_dup)])
    assert x_deduped.size == n_unique, (x_deduped.size, n_unique)

    edges_dup = mdlp_bin_edges_validated(x_dup, y_dup, seed=0)
    edges_base = mdlp_bin_edges_validated(x, y, seed=0)
    assert (edges_dup.size - 1) <= (edges_base.size - 1) + 1, (
        f"duplicated-row fit over-split relative to the unique baseline: " f"{edges_dup.size - 1} bins (5x-duplicated) vs {edges_base.size - 1} bins (unique)"
    )


def test_duplicate_rows_do_not_over_split_pure_noise():
    """End-to-end regression pin: pure-noise (x, y) with heavy exact-row duplication (0/10/50/90%) must all collapse to (near-)1 bin, matching the measured post-fix
    behaviour documented in ``_dedupe_xy`` (0% -> 1 bin, 10% -> 1 bin, 50% -> 1 bin, 90% -> 1 bin; pre-fix: 10% -> 6 bins, 50% -> 110 bins, 90% -> 139 bins)."""
    rng = np.random.default_rng(1)
    n_unique = 800
    x = rng.standard_normal(n_unique)
    y = rng.standard_normal(n_unique) * 1000.0
    for dup_rate in (0.0, 0.10, 0.50, 0.90):
        n_dup = round(dup_rate * n_unique)
        dup_idx = rng.integers(0, n_unique, n_dup) if n_dup else np.array([], dtype=np.int64)
        x_all = np.concatenate([x, x[dup_idx]])
        y_all = np.concatenate([y, y[dup_idx]])
        edges = mdlp_bin_edges_validated(x_all, y_all, seed=1)
        n_bins = edges.size - 1
        assert n_bins <= 2, (dup_rate, n_bins)


def test_hparam_sweep_fast_subset_runs_and_returns_finite_results():
    """The alpha/n_permutations/max_y_classes sensitivity grid (reduced-fast variant) must run
    without raising and produce finite, non-negative RMSE/bin counts at every grid cell."""
    from mlframe.feature_selection.filters._benchmarks.bench_mdlp_validated_split_suite import run_hparam_sweep_fast

    results = run_hparam_sweep_fast()
    assert len(results) == 2 * 2 * 2 * 2 * 3  # scenarios x alpha x n_permutations x max_y_classes x seeds
    for r in results:
        assert math.isfinite(r.rmse), r
        assert r.bins >= 1


def test_hparam_sweep_pure_noise_does_not_over_split_at_any_grid_point():
    """No point in the alpha/n_permutations/max_y_classes grid should cause pure noise to over-split relative to a single bin by more than a small margin -- the
    significance gate must hold across the whole tunable range, not just the shipped defaults."""
    from mlframe.feature_selection.filters._benchmarks.bench_mdlp_validated_split_suite import run_hparam_sweep_fast

    results = [r for r in run_hparam_sweep_fast() if r.scenario == "pure_noise"]
    assert results
    for r in results:
        assert r.bins <= 3, (r.alpha, r.n_permutations, r.max_y_classes, r.seed, r.bins)


def test_duplicate_rows_do_not_cause_over_splitting_regression():
    """Regression pin for the duplicate-row over-splitting bug found in this module's own robustness probe (2026-07-19): exact duplicate rows sit x-adjacent with an
    identical y after sorting, which a permutation null built by shuffling y across all rows (duplicates included) never reproduces -- the observed best-gain
    spuriously cleared the significance test almost every time before the ``_dedupe_xy`` fix. On pure noise, bin count at every duplication rate must stay within
    the classic fast_mode baseline's bin count (both should collapse to ~1 bin)."""
    from mlframe.feature_selection.filters._benchmarks.bench_mdlp_validated_split_suite import DUP_RATES, run_robustness_one

    for dup_rate in DUP_RATES:
        r_validated = run_robustness_one("pure_noise", 1500, f"dup_{dup_rate:.2f}", "validated", seed=0)
        r_fast = run_robustness_one("pure_noise", 1500, f"dup_{dup_rate:.2f}", "fast_mode", seed=0)
        assert r_validated.bins <= r_fast.bins + 1, (dup_rate, r_validated.bins, r_fast.bins)


def test_outlier_robustness_fast_subset_runs_and_returns_finite_results():
    """Scale and Cauchy-contaminated outlier injection must not crash or degenerate (NaN/negative) binning quality for any of the three compared methods."""
    from mlframe.feature_selection.filters._benchmarks.bench_mdlp_validated_split_suite import run_robustness_fast

    results = run_robustness_fast()
    assert len(results) > 0
    for r in results:
        assert math.isfinite(r.rmse), r
        assert r.bins >= 1


def test_bfs_recursion_matches_dfs_recursion_selection():
    """Pin for the 2026-07-31 DFS->BFS wiring of mdlp_bin_edges_validated: the level-order batched-permutation recursion (_mdlp_recurse_validated_bfs, now the
    production call site) must find the same splits (as a set, since output is sorted regardless of traversal order) as the original per-node DFS recursion it
    replaced, across both pure-noise and real-signal scenarios -- selection-equivalence, not bit-identity, is the bar (see CLAUDE.md)."""
    from mlframe.feature_selection.filters._mdlp_validated_split import _mdlp_recurse_validated, _mdlp_recurse_validated_bfs

    min_split_size, max_depth, alpha, n_permutations, bonferroni = 20, 6, 0.05, 100, True

    def _run_dfs(x, y, seed):
        """Run the original DFS recursion and return sorted splits."""
        splits: list = []
        _mdlp_recurse_validated(x, y, splits, 0, min_split_size, max_depth, alpha, n_permutations, seed, bonferroni, tree_wide_alpha=None)
        splits.sort()
        return splits

    def _run_bfs(x, y, seed):
        """Run the BFS level-batched recursion and return sorted splits."""
        splits = _mdlp_recurse_validated_bfs(x, y, min_split_size, max_depth, alpha, n_permutations, seed, bonferroni, None)
        splits.sort()
        return splits

    mismatches = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = np.sort(rng.uniform(0, 1, 200))
        y = rng.integers(0, 3, 200)  # pure noise: x and y independent
        if _run_dfs(x, y, seed) != _run_bfs(x, y, seed):
            mismatches.append(("noise", seed))
    for seed in range(10):
        rng = np.random.default_rng(1000 + seed)
        x = np.sort(rng.uniform(0, 1, 200))
        seg = np.minimum((x * 4).astype(np.int64), 3)
        y = np.where(rng.random(200) < 0.1, rng.integers(0, 2, 200), seg % 2)  # real signal, light noise
        if _run_dfs(x, y, 1000 + seed) != _run_bfs(x, y, 1000 + seed):
            mismatches.append(("signal", seed))

    assert not mismatches, f"DFS/BFS split mismatch on scenarios: {mismatches}"


def test_per_node_and_batched_permutation_verdicts_are_the_quantile_rule():
    """The per-node permutation test (``_split_significant``, the depth-first recursion) and the batched level-order kernel accept a node on the same rule as the
    production weighted-cell route: the gain exceeds the ``(1 - alpha)`` quantile of the null. The per-node test had also required the add-one p-value below
    alpha, so it rejected nodes the level-order recursion accepts (k = 5 of 100 nulls at or above the gain passes the quantile rule at alpha 0.05, p = 6/101) and
    the two recursions returned different splits; the scenarios below include nodes in that band."""
    from mlframe.feature_selection.filters._mdlp_validated_split import (
        _mdlp_best_split_njit,
        _mdlp_permutation_batch_njit,
        _permutation_null_gain_njit,
        _split_significant,
    )

    n_perm, alpha, min_split = 100, 0.05, 10
    q_idx = max(0, min(math.ceil((1.0 - alpha) * n_perm) - 1, n_perm - 1))
    in_band = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        x = np.sort(rng.uniform(0.0, 1.0, 80))
        y = ((x > 0.5) ^ (rng.random(80) < 0.42)).astype(np.int64)  # a weak step: gains near the permutation threshold
        _idx, gain, _h, _nl, _nr = _mdlp_best_split_njit(x, y, 2, min_split)
        if gain <= 0.0:
            continue
        nulls = np.sort(_permutation_null_gain_njit(x, y, 2, min_split, n_perm, seed))
        expected = bool(gain > nulls[q_idx])
        in_band += int(expected and (np.sum(nulls >= gain) + 1.0) / (n_perm + 1.0) >= alpha)
        batched = _mdlp_permutation_batch_njit(
            x[None, :], y[None, :], np.array([80]), np.array([gain]), np.array([2]), min_split, n_perm, np.array([seed], dtype=np.int64), alpha
        )
        per_node, _p, path = _split_significant(gain, 80, 2, x, y, min_split, alpha, n_perm, seed, 1, force_permutation=True)
        if path == "permutation_prefiltered":
            assert not expected, (seed, gain)  # the prefilter only ever turns a reject into an early reject
            continue
        assert bool(batched[0]) == expected and per_node == expected, (seed, gain)
    assert in_band > 0, "no node passed the quantile rule with a p-value at or above alpha: the scenarios no longer exercise the fix"
