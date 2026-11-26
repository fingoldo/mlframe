"""AUD23-21: ``batch_pair_mi_cuda_row_chunked`` with one row chunk and several pair-subchunks uploads the codes and the target to the device once, not once per pair-subchunk, and returns the same values."""

import itertools

import numpy as np
import pytest

import mlframe.feature_selection.filters._batch_pair_mi_cuda_kernels as K

pytestmark = pytest.mark.skipif(not K._CUDA_AVAIL, reason="numba.cuda not available on this host")


def _inputs(n=3000, cols=8, nb=6, ny=3, seed=0):
    """Random binned columns, a binned target and every column pair."""
    rng = np.random.default_rng(seed)
    data = np.column_stack([rng.integers(0, nb, n) for _ in range(cols)]).astype(np.int32)
    y = rng.integers(0, ny, n).astype(np.int32)
    pairs = list(itertools.combinations(range(cols), 2))
    return data, np.full(cols, nb, np.int32), y, np.bincount(y, minlength=ny) / n, np.array([p[0] for p in pairs], np.int64), np.array([p[1] for p in pairs], np.int64)


def _run(monkeypatch, subchunk_rows):
    """Run the row-chunked kernel with a forced plan (one row chunk, ``subchunk_rows`` pairs per subchunk) and count the uploads of the 2-D code matrix."""
    data, nbins, y, freqs_y, pa, pb = _inputs()
    plan = (data.shape[0], subchunk_rows, 1, -(-len(pa) // subchunk_rows))
    monkeypatch.setattr(K, "_plan_row_chunked_launches", lambda *a, **k: plan)
    uploads = []
    real = K._nb_cuda.to_device

    def counting(arr, *a, **k):
        """Count the uploads of the 2-D code matrix."""
        if getattr(arr, "ndim", 0) == 2 and getattr(arr, "dtype", None) == np.int32 and arr.shape[0] == data.shape[0]:
            uploads.append(arr.shape)
        return real(arr, *a, **k)

    monkeypatch.setattr(K._nb_cuda, "to_device", counting)
    return K.batch_pair_mi_cuda_row_chunked(data, pa, pb, nbins, y, freqs_y), len(uploads)


def test_the_codes_are_uploaded_once_for_many_pair_subchunks_and_the_values_do_not_change(monkeypatch):
    """Seven pair-subchunks of four pairs: one upload of the code matrix; the MI values equal those of a single subchunk."""
    many, uploads_many = _run(monkeypatch, 4)
    one, uploads_one = _run(monkeypatch, 10_000)
    assert uploads_many == 1 and uploads_one == 1
    np.testing.assert_array_equal(many, one)
