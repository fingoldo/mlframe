"""``dispatch_batch_pair_mi`` sizes and uploads only the columns its pairs read: the 100000 x 10000 fit asked for 3.74 GB (every column as int32) to score 10 pairs and was
refused to the host. The MI of a pair reads its two columns only, so the result equals the whole-matrix kernel's."""

import numpy as np

from mlframe.feature_selection.filters import batch_pair_mi_gpu as B


def _codes(n: int = 3000, k: int = 200, seed: int = 0):
    """Int8 codes of ``k`` columns with 6 bins and a 3-class target that depends on columns 7 and 150."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 6, (n, k)).astype(np.int8)
    y = ((data[:, 7] + data[:, 150]) % 3).astype(np.int64)
    nbins = np.full(k, 6, dtype=np.int64)
    freqs = np.bincount(y, minlength=3).astype(np.float64) / n
    return data, nbins, y, freqs


def test_few_pairs_of_a_wide_matrix_are_scored_on_their_columns(monkeypatch):
    """The dispatch sees the gathered columns (the pairs renumbered, the bin counts taken) and returns the whole-matrix MI."""
    data, nbins, y, freqs = _codes()
    pa = np.array([7, 150, 3, 199], dtype=np.int64)
    pb = np.array([150, 7, 42, 0], dtype=np.int64)
    ref = B._batch_pair_mi_cols(data, pa, pb, nbins, y, freqs)
    monkeypatch.setattr(B, "_CUDA_AVAIL", True)
    seen = []
    real = B._PairMiDispatch

    class Spy(real):  # type: ignore[misc, valid-type]
        """The real dispatch, the shape of its code matrix recorded; it runs the host kernel."""

        def __init__(self, factors_data, pair_a, pair_b, nbins_, classes_y, freqs_y):
            seen.append((factors_data.shape, pair_a.tolist(), pair_b.tolist(), nbins_.tolist()))
            super().__init__(factors_data, pair_a, pair_b, nbins_, classes_y, freqs_y)

        def tuned(self):
            """The host kernel on the gathered columns."""
            return self.njit_prange()

    monkeypatch.setattr(B, "_PairMiDispatch", Spy)
    monkeypatch.setattr(B, "_shared_fit_mask", lambda *a, **k: None)
    got, _tag = B.dispatch_batch_pair_mi(data, pa, pb, nbins, y, freqs)
    assert seen == [((3000, 6), [2, 4, 1, 5], [4, 2, 3, 0], [6] * 6)]  # columns 0, 3, 7, 42, 150, 199
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_pairs_over_most_columns_or_a_host_without_kernels_keep_the_matrix(monkeypatch):
    """No gather when the pairs read more than a quarter of the columns, or when no device kernel can run."""
    data, nbins, _y, _f = _codes()
    data, nbins = np.ascontiguousarray(data[:, :20]), nbins[:20]
    monkeypatch.setattr(B, "_CUDA_AVAIL", True)
    assert B._referenced_columns(data, np.arange(0, 10), np.arange(10, 20), nbins) is None
    got = B._referenced_columns(data, np.array([1]), np.array([4]), nbins)
    assert got is not None and got[0].shape == (3000, 2) and np.array_equal(got[0], data[:, [1, 4]])
    monkeypatch.setattr(B, "_CUDA_AVAIL", False)
    monkeypatch.setattr(B, "_CUPY_AVAIL", False)
    assert B._referenced_columns(data, np.array([1]), np.array([4]), nbins) is None
