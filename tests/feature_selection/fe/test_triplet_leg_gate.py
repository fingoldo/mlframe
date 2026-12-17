"""A cross-basis triplet is kept only when every leg adds information beyond the product of the other two."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._orthogonal_triplet_fe import hybrid_orth_mi_triplet_fe


def _frame(kind: str, seed: int = 0, n: int = 6000):
    """Three signal columns s0..s2 plus six noise columns; ``xor``: y = 1{s0 s1 s2 > 0} (zero marginal MI per leg), ``linear``: a linear threshold, ``nan``: linear
    with 30% missing values per column."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((n, 3))
    X = pd.DataFrame({**{f"s{i}": s[:, i] for i in range(3)}, **{f"n{i}": rng.standard_normal(n) for i in range(6)}})
    if kind == "xor":
        y = (s[:, 0] * s[:, 1] * s[:, 2] > 0).astype(int)
    else:
        y = (2.0 * s[:, 0] - 1.3 * s[:, 1] + 0.8 * s[:, 2] + 0.3 * rng.standard_normal(n) > 0).astype(int)
    if kind == "nan":
        for c in X.columns:
            X.loc[rng.choice(n, int(0.3 * n), replace=False), c] = np.nan
    return X, y


@pytest.mark.parametrize("kind", ["xor", "linear", "nan"])
def test_a_noise_leg_does_not_ride_on_a_signal_pair_and_the_xor_triplet_stays(kind):
    """Regression: the triplet gate only asked for conditional MI given the strongest leg, so ``n1*s0*s1`` (a noise leg on the s0, s1 pair) passed on the pair's
    information and, under emit_both, put n1 into the raw output (NaN-heavy robustness fixtures). The 3-way XOR, whose legs have no marginal MI, must still pass."""
    X, y = _frame(kind)
    X_aug, _, scores = hybrid_orth_mi_triplet_fe(X, y)
    kept = [c for c in X_aug.columns if "*" in str(c)]
    assert kept and all(str(c).split("__")[0] == "s0*s1*s2" for c in kept), (kept, scores[["engineered_col", "cmi_gain", "leg_gain"]].head(6))


def _rebuild_leg_gain(X, legs, eng_name, y_codes, max_degree, basis, nbins, seed, n_tests):
    """The leg gain with each shuffled triplet rebuilt from the shuffled raw leg through ``generate_triplet_cross_basis_features`` (the first implementation), over the
    permutations the gate draws (``leg_permutations_host`` from one seed per leg off the candidate's generator)."""
    import zlib

    from scipy.stats import norm

    from mlframe.feature_selection.filters import _orthogonal_triplet_fe as tri
    from mlframe.feature_selection.filters._triplet_leg_null_device import leg_permutations_host

    crit = tri._crit_np_dtype()
    eng = tri.generate_triplet_cross_basis_features(X, [tuple(legs)], max_degree=max_degree, basis=basis)
    eng_codes = tri._quantile_codes(eng[eng_name].to_numpy(dtype=crit), nbins)
    rng = np.random.default_rng([int(seed), zlib.crc32(str(eng_name).encode())])
    z = float(norm.isf(tri.LEG_NULL_ALPHA / max(1, int(n_tests))))
    worst = float("inf")
    for leg in legs:
        o1, o2 = [other for other in legs if other != leg][:2]
        pair_codes = tri._quantile_codes(X[o1].to_numpy(dtype=crit) * X[o2].to_numpy(dtype=crit), nbins)
        observed = tri._stratified_cmi(eng_codes, y_codes, pair_codes)
        Xs = X[list(legs)].copy()
        null = np.empty(tri.LEG_NULL_SHUFFLES, dtype=crit)
        perms = leg_permutations_host(int(rng.integers(0, 2**62)), tri.LEG_NULL_SHUFFLES, len(X))
        for b in range(tri.LEG_NULL_SHUFFLES):
            Xs[leg] = X[leg].to_numpy()[perms[b]]
            shuffled = tri.generate_triplet_cross_basis_features(Xs, [tuple(legs)], max_degree=max_degree, basis=basis)
            null[b] = tri._stratified_cmi(tri._quantile_codes(shuffled[eng_name].to_numpy(dtype=crit), nbins), y_codes, pair_codes)
        worst = min(worst, observed - (float(null.mean()) + z * float(null.std(ddof=1))))
        if worst <= 0:
            break
    return worst


@pytest.mark.parametrize("kind", ["xor", "linear", "nan"])
@pytest.mark.parametrize("legs", [("s0", "s1", "s2"), ("s0", "s1", "n1")])
def test_leg_gain_from_permuted_basis_equals_the_rebuild(kind, legs):
    """The leg gain built from the permuted basis column of the shuffled leg equals the per-shuffle rebuild through the frame generator (the fill, the basis route
    and the preprocess read permutation-invariant statistics), on clean and on NaN-heavy legs."""
    from mlframe.feature_selection.filters import _orthogonal_triplet_fe as tri

    X, y = _frame(kind, n=3000)
    y_codes = np.asarray(tri.coerce_y_classif(y))
    eng = tri.generate_triplet_cross_basis_features(X, [legs], max_degree=1, basis="auto")
    name = str(eng.columns[0])
    got = tri._weakest_leg_gain(X, legs, name, y_codes, 1, "auto", 10, 0, 6)
    want = _rebuild_leg_gain(X, legs, name, y_codes, 1, "auto", 10, 0, 6)
    assert np.isclose(got, want, rtol=1e-6, atol=1e-9), (got, want)


@pytest.mark.parametrize("kind", ["xor", "nan"])
@pytest.mark.parametrize("li", [0, 2])
def test_leg_null_on_the_device_equals_the_host_loop(kind, li, monkeypatch):
    """The device null (permuted products, radix order statistics, count launch, one table launch) equals the host rebuild per permutation, value for value."""
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters import _orthogonal_triplet_fe as tri
    from mlframe.feature_selection.filters._triplet_leg_null_device import leg_null_device, leg_permutations_host

    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    X, y = _frame(kind, n=4000)
    legs = ("s0", "s1", "s2")
    name = str(tri.generate_triplet_cross_basis_features(X, [legs], max_degree=1, basis="auto").columns[0])
    h = tri._triplet_cell_basis_columns(X, legs, name, 1, "auto")
    y_codes = np.asarray(tri.coerce_y_classif(y))
    crit = tri._crit_np_dtype()
    others = [leg for k, leg in enumerate(legs) if k != li]
    pair_codes = tri._quantile_codes(X[others[0]].to_numpy(dtype=crit) * X[others[1]].to_numpy(dtype=crit), 10)
    got = leg_null_device(h, li, 12345, 7, 10, y_codes, pair_codes, tri._MIN_STRATUM_ROWS)
    perms = leg_permutations_host(12345, 7, len(X))
    parts = list(h)
    want = []
    for b in range(perms.shape[0]):
        parts[li] = h[li][perms[b]]
        want.append(tri._stratified_cmi(tri._quantile_codes(tri._cell_product(parts).astype(crit), 10), y_codes, pair_codes))
    assert got is not None and np.array_equal(got, np.asarray(want)), (got, want)  # None: the device route declined


def test_weakest_leg_gain_routes_its_null_to_the_device(monkeypatch):
    """With the device chosen the gate's null comes from ``leg_null_device`` (one call per leg checked), not from the host loop."""
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters import _orthogonal_triplet_fe as tri
    from mlframe.feature_selection.filters import _triplet_leg_null_device as dev

    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    calls = []
    real = dev.leg_null_device

    def spy(*a, **k):
        """Record whether the device route answered."""
        out = real(*a, **k)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(dev, "leg_null_device", spy)
    X, y = _frame("xor", n=4000)
    legs = ("s0", "s1", "s2")
    name = str(tri.generate_triplet_cross_basis_features(X, [legs], max_degree=1, basis="auto").columns[0])
    tri._weakest_leg_gain(X, legs, name, np.asarray(tri.coerce_y_classif(y)), 1, "auto", 10, 0, 3)
    assert calls and all(calls)


def test_leg_permutations_are_shuffles_of_the_rows():
    """Every row of ``leg_permutations_host`` is a permutation of the rows (also for a row count far from a power of four), the rows differ, and a permutation moves almost every
    row and keeps no trace of the row order (rank correlation of row and source near 0)."""
    from scipy.stats import spearmanr

    from mlframe.feature_selection.filters._triplet_leg_null_device import leg_permutations_host

    for n in (1, 2, 17, 1000, 70001):
        perms = leg_permutations_host(7, 5, n)
        assert np.array_equal(np.sort(perms, axis=1), np.broadcast_to(np.arange(n), (5, n))), n  # five rows, each a permutation of the n rows
    perms = leg_permutations_host(7, 5, 70001)
    assert len({p.tobytes() for p in perms}) == 5
    for p in perms:
        assert int((p == np.arange(p.size)).sum()) < 10
        assert abs(spearmanr(np.arange(p.size), p)[0]) < 0.02
