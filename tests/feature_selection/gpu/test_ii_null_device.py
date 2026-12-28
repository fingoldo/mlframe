"""Permutation null of the pair interaction information on the device: the KTC entry, parity with the host kernel, the routed floor and the declines."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _interaction_information as II
from mlframe.feature_selection.filters import _interaction_information_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._cuda_probe import cuda_available

needs_cuda = pytest.mark.skipif(not cuda_available(), reason="needs a CUDA device")


def test_registered_with_four_placements():
    """The null maxima entry is swept in every placement where cupy imports, and in host/host alone where it does not (macOS, CPU-only installs)."""
    want = F.SWEEP_PLACEMENTS if F._cupy_usable() else (("host", "host"),)
    assert len(F.SWEEP_PLACEMENTS) == 4
    assert K._NULL_SPEC is not None and tuple(K._NULL_SPEC.residencies) == want


@needs_cuda
@pytest.mark.parametrize("n", [3_001, 40_000])
def test_device_maxima_equal_the_host_kernel(n):
    """Every shuffle's largest MM-corrected II is the host kernel's to rounding."""
    from mlframe.feature_selection.filters._interaction_information_null_gpu import null_pair_ii_maxes_dev

    args = K._null_sweep_inputs({"n_samples": n})
    dev = null_pair_ii_maxes_dev(*args)
    assert dev is not None
    got, want = dev.get(), K._null_host(*args)
    assert np.allclose(got, want, rtol=1e-9, atol=1e-14), np.max(np.abs(got - want))


@needs_cuda
@pytest.mark.parametrize("variant", ["v1", "i8", "pe"])
@pytest.mark.parametrize("n", [4_000, 4_001, 4_002, 4_003])
def test_every_kernel_version_equals_the_host_at_every_row_remainder(variant, n):
    """Each version, for every row count modulo 4 (the byte kernels read four rows per load and the tail one by one), equals the host kernel."""
    from mlframe.feature_selection.filters._interaction_information_null_gpu import null_pair_ii_maxes_dev

    args = K._null_sweep_inputs({"n_samples": n})
    dev = null_pair_ii_maxes_dev(*args, variant=variant)
    np.testing.assert_allclose(dev.get(), K._null_host(*args), rtol=1e-9, atol=1e-14)


@needs_cuda
def test_the_default_route_is_the_block_epilogue_and_wide_codes_take_v1(monkeypatch):
    """Bins up to 128 take ``pe``; a column of more bins takes the int32 kernels, which still equal the host."""
    from mlframe.feature_selection.filters import _interaction_information_null_gpu as G

    taken = []
    real = G._kernels
    monkeypatch.setattr(G, "_kernels", lambda cp, variant="v1": taken.append(variant) or real(cp, variant))
    args = K._null_sweep_inputs({"n_samples": 3_000})
    G.null_pair_ii_maxes_dev(*args)
    rng = np.random.default_rng(7)
    n = 3_000
    codes = np.stack([rng.integers(0, 150, n), rng.integers(0, 3, n), rng.integers(0, 4, n)]).astype(np.int32)
    nb = np.array([150, 3, 4], dtype=np.int64)
    a, b = np.array([0, 1], dtype=np.int64), np.array([1, 2], dtype=np.int64)
    ys = np.stack([rng.permutation(np.arange(n) % 2) for _ in range(5)]).astype(np.int32).T
    wide = G.null_pair_ii_maxes_dev(ys, codes, nb, a, b, 2, True)
    assert taken == ["pe", "v1"]
    np.testing.assert_allclose(wide.get(), K._null_host(ys, codes, nb, a, b, 2, True), rtol=1e-9, atol=1e-14)


@needs_cuda
def test_the_pair_statistic_feeds_the_maxima():
    """Deletion mutation of the block epilogue: zeroed pair MIs (the epilogue's output) change the maxima, so the parity above is the epilogue's and not a fallback's."""
    from mlframe.feature_selection.filters import _interaction_information_null_gpu as G

    args = K._null_sweep_inputs({"n_samples": 5_000})
    good = G.null_pair_ii_maxes_dev(*args, variant="pe").get()
    src = G._SRC
    try:
        G._SRC = src.replace("table_mi_block(counts, k_x, k_y, inv_n, py, wsum, wocc, &pair_mi, &k_j);", "table_mi_block(counts, k_x, k_y, inv_n, py, wsum, wocc, &pair_mi, &k_j); pair_mi = 0.0;")
        assert G._SRC != src
        for key in ("module", "pe"):
            G._MODULES.pop(key, None)
        broken = G.null_pair_ii_maxes_dev(*args, variant="pe").get()
    finally:
        G._SRC = src
        for key in ("module", "pe"):
            G._MODULES.pop(key, None)
    assert not np.allclose(broken, good)


@needs_cuda
def test_uneven_bins_and_three_classes():
    """Columns with different bin counts and a three-class target: the pair code ``a * k_b + b`` and the per-column tables match the host."""
    from mlframe.feature_selection.filters._interaction_information_null_gpu import null_pair_ii_maxes_dev

    rng = np.random.default_rng(4)
    n = 5_000
    nb = np.array([2, 3, 5, 9, 4, 13, 6], dtype=np.int64)
    y = rng.integers(0, 3, n).astype(np.int32)
    codes = np.stack([(rng.integers(0, k, n) + (y if c % 2 else 0)) % k for c, k in enumerate(nb)]).astype(np.int32)
    a = np.array([0, 1, 2, 3, 5, 6, 4], dtype=np.int64)
    b = np.array([1, 2, 3, 5, 6, 0, 3], dtype=np.int64)
    ys = np.stack([rng.permutation(y) for _ in range(9)]).astype(np.int32)
    for variant in ("v1", "i8", "pe"):
        for mm in (True, False):
            dev = null_pair_ii_maxes_dev(ys.T, codes, nb, a, b, 3, mm, variant=variant)
            np.testing.assert_allclose(dev.get(), K._null_host(ys.T, codes, nb, a, b, 3, mm), rtol=1e-9, atol=1e-14, err_msg=f"{variant} mm={mm}")


@needs_cuda
def test_the_floor_is_the_same_on_both_routes(monkeypatch):
    """``pooled_pair_ii_null_floor`` gives the host loop's floor when the cache picks the device, and the device route did run."""
    from mlframe.feature_selection.filters import _interaction_information_null_gpu as G

    rng = np.random.default_rng(1)
    n, m = 20_000, 10
    data = rng.integers(0, 6, (n, m)).astype(np.int32)
    y = ((data[:, 0] + data[:, 1]) % 2).astype(np.int64)
    pa = np.array([0, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
    pb = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    kw = dict(nbins=np.full(m, 6), pair_a=pa, pair_b=pb, marginal_mi_a=np.zeros(8), marginal_mi_b=np.zeros(8), classes_y=y, freqs_y=np.bincount(y), n_permutations=11, random_seed=3)
    monkeypatch.setattr(K, "null_maxes_prefer_device", lambda n_rows: False)
    host = II.pooled_pair_ii_null_floor(data, **kw)
    calls = []
    real = G.null_pair_ii_maxes_dev
    monkeypatch.setattr(G, "null_pair_ii_maxes_dev", lambda *a, **_kwargs: calls.append(1) or real(*a, **_kwargs))
    monkeypatch.setattr(K, "null_maxes_prefer_device", lambda n_rows: True)
    monkeypatch.setattr(K._NULL_SPEC, "choose", lambda **kw: "device")
    dev = II.pooled_pair_ii_null_floor(data, **kw)
    assert calls, "the device route did not run"
    assert host > 0 and dev == pytest.approx(host, rel=1e-9, abs=1e-15)


@needs_cuda
def test_declines_return_none():
    """A target of more than 64 classes and a pair table over 48 KB of shared memory leave the work to the host."""
    from mlframe.feature_selection.filters._interaction_information_null_gpu import null_pair_ii_maxes_dev

    n = 500
    codes = np.zeros((2, n), dtype=np.int32)
    ys = np.zeros((n, 3), dtype=np.int32)
    one = np.array([0], dtype=np.int64)
    two = np.array([1], dtype=np.int64)
    assert null_pair_ii_maxes_dev(ys, codes, np.array([2, 2]), one, two, 65, True) is None
    assert null_pair_ii_maxes_dev(ys, codes, np.array([120, 120]), one, two, 2, True) is None


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """The null entry's sweep runs in each placement."""
    a = K._null_auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
