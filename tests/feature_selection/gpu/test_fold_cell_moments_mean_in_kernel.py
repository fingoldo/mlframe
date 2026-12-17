"""``fold_cell_moments`` forms the (fold, cell) means inside its second pass: the means equal the host-side division bit for bit, the centred moments a numpy count; its first pass
runs on the stream's zeroed accumulators with no memset (default) or into one zeroed buffer (``MLFRAME_FOLD_SUMS_ONCE=0``)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _cell_moments_kernel as mod


def _inputs(seed, n, nf, nc):
    """Codes, values, finiteness weights (some rows 0.0) and folds."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, nc, n).astype(np.int64)
    v = rng.standard_normal(n) * 3.0 + 1.0
    fin = (rng.random(n) > 0.1).astype(np.float64)
    v = np.where(fin > 0, v, 0.0)
    fold = rng.integers(0, nf, n).astype(np.int64)
    return codes, v, fin, fold


def _reference(codes, v, fin, fold, nf, nc):
    """Per-fold numpy moments of the train rows (finite rows outside the fold)."""
    cnt = np.zeros((nf, nc))
    mean = np.zeros((nf, nc))
    cm = np.zeros((3, nf, nc))
    for f in range(nf):
        tr = (fold != f) & (fin > 0)
        for c in range(nc):
            x = v[tr & (codes == c)]
            cnt[f, c] = x.size
            m = x.sum() / max(x.size, 1.0)
            mean[f, c] = m
            d = x - m
            cm[:, f, c] = [(d**2).sum(), (d**3).sum(), (d**4).sum()]
    return cnt, mean, cm


@pytest.mark.parametrize("once", ["1", "0"])
@pytest.mark.parametrize("n,nf,nc", [(1, 2, 1), (5000, 5, 12), (40000, 10, 30), (20000, 5, 400)])
def test_moments_match_numpy_and_means_are_the_division(n, nf, nc, once, monkeypatch):
    """Shapes on both sides of the shared limit of the in-kernel means (4 * folds * cells doubles): same results either way."""
    monkeypatch.setenv("MLFRAME_FOLD_SUMS_ONCE", once)
    codes, v, fin, fold = _inputs(n + nf + nc, n, nf, nc)
    out = mod.fold_cell_moments(cp, cp.asarray(codes), cp.asarray(v), cp.asarray(fin), cp.asarray(fold), nf, nc)
    assert len(out) == 5  # counts, means and the three central moments
    cnt, mean, cm2, cm3, cm4 = (cp.asnumpy(a) for a in out)
    s1 = cp.asnumpy(out[0].base[1])  # the sums table of the first pass (the row after the counts in the one zeroed buffer)
    np.testing.assert_array_equal(mean, s1 / np.maximum(cnt, 1.0))
    ref_cnt, ref_mean, ref_cm = _reference(codes, v, fin, fold, nf, nc)
    np.testing.assert_array_equal(cnt, ref_cnt)
    np.testing.assert_allclose(mean, ref_mean, rtol=1e-12, atol=1e-12)
    for got, want in zip((cm2, cm3, cm4), ref_cm):
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


def test_the_mean_pass_runs_and_skips_the_host_division(monkeypatch):
    """At a shape the shared table holds, the in-kernel means pass runs and no ``maximum`` launch is made."""
    ran = []
    real = mod._fold_mean_kernel

    def spy(cp_):
        """Record the means-pass lookup."""
        ran.append(True)
        return real(cp_)

    monkeypatch.setattr(mod, "_fold_mean_kernel", spy)
    monkeypatch.setattr(cp, "maximum", lambda *a, **k: pytest.fail("host-side mean division ran"))
    codes, v, fin, fold = _inputs(1, 3000, 5, 12)
    mod.fold_cell_moments(cp, cp.asarray(codes), cp.asarray(v), cp.asarray(fin), cp.asarray(fold), 5, 12)
    assert ran == [True]


def test_first_pass_needs_no_memset_and_leaves_its_accumulators_zero(monkeypatch):
    """Repeated calls of changing shapes on the default route: no ``cupy.zeros``, the counts equal numpy's every time, and the stream's accumulators and arrival counter are zero after each."""
    from mlframe.feature_selection.filters._zeroed_workspace import zeroed_workspace

    monkeypatch.setenv("MLFRAME_FOLD_SUMS_ONCE", "1")
    calls = []
    real = cp.zeros
    monkeypatch.setattr(cp, "zeros", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    for seed, (n, nf, nc) in enumerate(((5000, 5, 12), (300, 3, 40), (40000, 10, 30), (5000, 5, 12))):
        codes, v, fin, fold = _inputs(seed, n, nf, nc)
        out = mod.fold_cell_moments(cp, cp.asarray(codes), cp.asarray(v), cp.asarray(fin), cp.asarray(fold), nf, nc)
        ref_cnt, _m, ref_cm = _reference(codes, v, fin, fold, nf, nc)
        np.testing.assert_array_equal(cp.asnumpy(out[0]), ref_cnt)
        np.testing.assert_allclose(cp.asnumpy(out[2]), ref_cm[0], rtol=1e-9, atol=1e-9)
        assert float(cp.abs(zeroed_workspace(cp, "fold_cell_sums_acc", 1, np.float64)).sum()) == 0.0
        assert int(zeroed_workspace(cp, "fold_cell_sums_arrivals", 1, np.uint32).sum()) == 0
    assert not calls
